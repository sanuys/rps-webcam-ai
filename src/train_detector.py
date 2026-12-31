"""Train HandDetector from random weights.  Re-running the same command resumes."""
import argparse
import json
import random
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from common import DATA, EMA, MODELS, RUNS, colour_noise, log_line, lr_at, make_optimizer, normalize, save_atomic
from models import DET_SIZE, DET_STRIDE, HandDetector, count_params

G = DET_SIZE // DET_STRIDE


def load_frame(f, train, seed):
    """-> uint8 image (3,192,192) and hand boxes [cx,cy,w,h] in input pixels."""
    rng = random.Random(seed)
    with Image.open(DATA / f["path"]) as im:
        im.draft("RGB", (DET_SIZE, DET_SIZE))
        im = im.convert("RGB")
    b = np.array(f["boxes"], np.float32).reshape(-1, 4)
    b = np.stack([b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2, b[:, 2], b[:, 3]], 1)
    if train:
        if rng.random() < 0.5:
            im = im.transpose(Image.FLIP_LEFT_RIGHT)
            b[:, 0] = 1 - b[:, 0]
        r = rng.random()
        if r < 0.10:      # arm coming from the side
            im = im.transpose(Image.ROTATE_90)
            b = np.stack([b[:, 1], 1 - b[:, 0], b[:, 3], b[:, 2]], 1)
        elif r < 0.20:
            im = im.transpose(Image.ROTATE_270)
            b = np.stack([1 - b[:, 1], b[:, 0], b[:, 3], b[:, 2]], 1)
    W, H = im.size
    b = b * np.array([W, H, W, H], np.float32)
    side, cx, cy = max(W, H), W / 2, H / 2
    if train:
        if len(b) and rng.random() < 0.4:   # zoom to a hand: webcam users sit close
            h = b[rng.randrange(len(b))]
            side = max(h[2], h[3]) * np.exp(rng.uniform(np.log(1.3), np.log(5)))
            cx = h[0] + rng.uniform(-0.35, 0.35) * side
            cy = h[1] + rng.uniform(-0.35, 0.35) * side
        else:
            side *= np.exp(rng.uniform(np.log(0.6), np.log(1.25)))
            cx += rng.uniform(-0.2, 0.2) * W
            cy += rng.uniform(-0.2, 0.2) * H
    x0, y0, side = round(cx - side / 2), round(cy - side / 2), max(8, round(side))
    im = im.crop((x0, y0, x0 + side, y0 + side)).resize((DET_SIZE, DET_SIZE), Image.BILINEAR)
    b = (b - np.array([x0, y0, 0, 0], np.float32)) * (DET_SIZE / side)
    lo = np.clip(b[:, :2] - b[:, 2:] / 2, 0, DET_SIZE)
    hi = np.clip(b[:, :2] + b[:, 2:] / 2, 0, DET_SIZE)
    area = np.maximum(b[:, 2] * b[:, 3], 1e-6)
    keep = ((hi - lo).prod(1) / area > 0.4) & ((hi - lo).min(1) > 4)
    b = np.concatenate([(lo + hi) / 2, hi - lo], 1)[keep]
    return np.asarray(im).transpose(2, 0, 1), b


def batches(frames, order, bs, train, seed, workers=3):
    """Decode in background threads and keep a few batches ready."""
    def make(k):
        idx = order[k * bs:(k + 1) * bs]
        items = [load_frame(frames[i], train, seed * 1_000_003 + int(i)) for i in idx]
        return torch.from_numpy(np.stack([a for a, _ in items])), [b for _, b in items]

    n = len(order) // bs if train else -(-len(order) // bs)
    with ThreadPoolExecutor(workers) as ex:
        q, nxt = deque(), 0
        while nxt < n or q:
            while nxt < n and len(q) < 6:
                q.append(ex.submit(make, nxt))
                nxt += 1
            yield q.popleft().result()


def targets(boxes):
    n = len(boxes)
    heat = torch.zeros(n, G, G)
    ys, xs = torch.meshgrid(torch.arange(G) + 0.0, torch.arange(G) + 0.0, indexing="ij")
    pos, reg = [], []
    for i, bb in enumerate(boxes):
        for cx, cy, w, h in bb.tolist():
            gx, gy = cx / DET_STRIDE, cy / DET_STRIDE
            ix, iy = min(G - 1, int(gx)), min(G - 1, int(gy))
            sx, sy = max(0.6, w / DET_STRIDE / 6), max(0.6, h / DET_STRIDE / 6)
            g = torch.exp(-((xs - ix) ** 2 / (2 * sx * sx) + (ys - iy) ** 2 / (2 * sy * sy)))
            heat[i] = torch.maximum(heat[i], g)
            pos.append((i, iy, ix))
            reg.append((gx - ix, gy - iy, np.log(w / DET_STRIDE), np.log(h / DET_STRIDE)))
    return heat, torch.tensor(pos).long().reshape(-1, 3), torch.tensor(reg).float().reshape(-1, 4)


def loss_fn(out, heat, pos, reg):
    logit = out[:, 0]
    p = torch.sigmoid(logit)
    is_pos = heat > 0.999
    # penalty-reduced focal loss: easy background and cells next to a centre count less
    l_pos = F.softplus(-logit) * (1 - p) ** 2
    l_neg = F.softplus(logit) * p ** 2 * (1 - heat) ** 4
    n = max(1, len(pos))
    l_heat = torch.where(is_pos, l_pos, l_neg).sum() / n
    if len(pos) == 0:
        return l_heat, l_heat.detach()
    r = out[pos[:, 0], 1:, pos[:, 1], pos[:, 2]]
    l_reg = F.l1_loss(r, reg)

    def xyxy(t):
        wh = torch.exp(t[:, 2:].clamp(-3, 4))
        return torch.cat([t[:, :2] - wh / 2, t[:, :2] + wh / 2], 1)
    a, b = xyxy(r), xyxy(reg)
    inter = (torch.minimum(a[:, 2:], b[:, 2:]) - torch.maximum(a[:, :2], b[:, :2])).clamp(0).prod(1)
    union = (a[:, 2:] - a[:, :2]).prod(1) + (b[:, 2:] - b[:, :2]).prod(1) - inter
    hull = (torch.maximum(a[:, 2:], b[:, 2:]) - torch.minimum(a[:, :2], b[:, :2])).prod(1)
    giou = inter / union - (hull - union) / hull
    l_box = (1 - giou).mean() + l_reg
    return l_heat + 2 * l_box, l_heat.detach()


def decode(out, k=8):
    """Local maxima of the heatmap -> [score, cx, cy, w, h] in input pixels, after NMS."""
    heat = torch.sigmoid(out[:, :1])
    heat = heat * (F.max_pool2d(heat, 3, 1, 1) == heat)
    score, idx = heat.flatten(1).topk(k)
    res = []
    for i in range(out.shape[0]):
        iy, ix = idx[i] // G, idx[i] % G
        r = out[i, 1:, iy, ix]
        d = torch.stack([score[i], (ix + r[0]) * DET_STRIDE, (iy + r[1]) * DET_STRIDE,
                         r[2].clamp(-3, 4).exp() * DET_STRIDE, r[3].clamp(-3, 4).exp() * DET_STRIDE], 1).numpy()
        keep = []
        for row in d:
            if all(iou(row[1:], o[1:]) < 0.45 for o in keep):
                keep.append(row)
        res.append(np.array(keep))
    return res


def iou(a, b):
    lo = np.maximum(a[:2] - a[2:] / 2, b[:2] - b[2:] / 2)
    hi = np.minimum(a[:2] + a[2:] / 2, b[:2] + b[2:] / 2)
    i = np.prod(np.clip(hi - lo, 0, None))
    return i / (a[2] * a[3] + b[2] * b[3] - i + 1e-9)


@torch.no_grad()
def evaluate(model, frames, thr=0.35):
    """AP at IoU 0.5, plus precision/recall at the threshold used by the app."""
    rows, n_gt = [], 0
    for x, boxes in batches(frames, np.arange(len(frames)), 64, False, 0):
        for dets, gt in zip(decode(model(normalize(x))), boxes):
            n_gt += len(gt)
            used = set()
            for d in dets:
                best = max(((iou(d[1:], g), j) for j, g in enumerate(gt) if j not in used), default=(0, -1))
                if best[0] >= 0.5:
                    used.add(best[1])
                rows.append((d[0], best[0] >= 0.5))
    rows.sort(key=lambda r: -r[0])
    s = np.array([r[0] for r in rows])
    tp = np.cumsum([r[1] for r in rows])
    rec, prec = tp / n_gt, tp / np.arange(1, len(rows) + 1)
    env = np.maximum.accumulate(prec[::-1])[::-1]
    ap = float(np.sum(np.diff(np.concatenate([[0], rec])) * env))
    k = int((s >= thr).sum()) - 1
    return dict(ap50=ap, precision=float(prec[k]), recall=float(rec[k]), hands=n_gt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: use only N frames")
    ap.add_argument("--name", default="detector")
    a = ap.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(4)
    allf = json.loads((DATA / "processed" / "frames.json").read_text())
    tr = [f for f in allf if f["split"] == "train"]
    va = [f for f in allf if f["split"] == "val"]
    random.Random(0).shuffle(va)
    va = va[:1500]
    if a.limit:
        tr, va = tr[:: max(1, len(tr) // a.limit)][: a.limit], va[:128]
    model = HandDetector().to(memory_format=torch.channels_last)
    ema, opt = EMA(model), make_optimizer(model, a.lr, 0.05)
    per, total = len(tr) // a.bs, a.epochs * (len(tr) // a.bs)
    ck, start, best, step = RUNS / a.name / "last.pt", 0, -1.0, 0
    if ck.exists():
        s = torch.load(ck, weights_only=True)
        model.load_state_dict(s["model"]); ema.model.load_state_dict(s["ema"]); opt.load_state_dict(s["opt"])
        ema.n, start, best, step = s["n"], s["epoch"], s["best"], s["step"]
        print("resume at epoch", start + 1)
    print(f"params {count_params(model):,}  train {len(tr)}  val {len(va)}  random initial weights", flush=True)
    for ep in range(start, a.epochs):
        model.train()
        t, tot, heat_l = time.time(), 0.0, 0.0
        order = np.random.default_rng(1000 + ep).permutation(len(tr))
        for x, boxes in batches(tr, order, a.bs, True, ep + 1):
            for g in opt.param_groups:
                g["lr"] = lr_at(step, total, a.lr, min(500, total // 5))
            loss, lh = loss_fn(model(colour_noise(x).contiguous(memory_format=torch.channels_last)), *targets(boxes))
            if not torch.isfinite(loss):
                raise RuntimeError(f"loss is not finite at step {step}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            ema.update(model)
            step += 1
            tot += loss.item(); heat_l += lh.item()
            if step % 200 == 0:
                print(f"  step {step}/{total} loss {loss.item():.3f}", flush=True)
        m = evaluate(ema.model, va)
        log_line(RUNS / a.name / "log.jsonl", dict(epoch=ep + 1, loss=tot / per, heat_loss=heat_l / per, **m, sec=round(time.time() - t)))
        if m["ap50"] > best:
            best = m["ap50"]
            save_atomic(ema.model.state_dict(), (RUNS if a.limit else MODELS) / f"{a.name}.pt")
        save_atomic(dict(model=model.state_dict(), ema=ema.model.state_dict(), opt=opt.state_dict(),
                         n=ema.n, epoch=ep + 1, best=best, step=step), ck)


if __name__ == "__main__":
    main()
