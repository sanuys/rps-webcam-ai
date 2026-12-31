"""Train GestureNet from random weights.  Re-running the same command resumes."""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch
import torch.nn.functional as F

from common import DATA, EMA, MODELS, RUNS, colour_noise, log_line, lr_at, make_optimizer, normalize, save_atomic
from models import CLASSES, CLS_SIZE, FINE, FINE_TO_ANSWER, GestureNet, answer_probs, count_params
from prepare_data import AMBIGUOUS, CONTEXT

VIEW = 1.3   # the network sees a square 1.3 x the longest side of the hand box


def view(x, angle, zoom, dx, dy, flip):
    """Rotate / zoom / shift / mirror a batch of stored crops and sample 96x96."""
    c, s = torch.cos(angle) * zoom, torch.sin(angle) * zoom
    theta = torch.stack([torch.stack([c * flip, -s, dx], 1), torch.stack([s * flip, c, dy], 1)], 1)
    grid = F.affine_grid(theta, (len(x), 3, CLS_SIZE, CLS_SIZE), align_corners=False)
    return F.grid_sample(x.float(), grid, mode="bilinear", padding_mode="border", align_corners=False)


def allowed_mask(raw):
    """Which fine classes count as correct.  Roboflow only says rock/paper/scissors, so any
    fine gesture belonging to that answer is accepted."""
    m = np.zeros((len(raw), len(FINE)), np.float32)
    for i, r in enumerate(raw):
        if r.startswith("rps_"):
            m[i] = np.array(FINE_TO_ANSWER) == CLASSES.index(r[4:])
        else:
            m[i, FINE.index(r)] = 1
    return m


def set_loss(logits, mask):
    """-log(total probability given to the accepted classes), one value per image."""
    return logits.logsumexp(1) - logits.masked_fill(mask == 0, -1e4).logsumexp(1)


def augment(x, strength=1.0):
    """strength 0..1: start easy, become harder while training."""
    n, a = len(x), strength
    u = lambda lo, hi: torch.empty(n).uniform_(lo, hi)
    angle = torch.where(torch.rand(n) < 0.2 * a, u(-1.9, 1.9), torch.randn(n) * 0.3 * a)   # arm from the side
    zoom = u(1.3 - 0.25 * a, 1.3 + 0.3 * a) / CONTEXT
    x = view(x, angle, zoom, u(-0.1, 0.1) * a, u(-0.1, 0.1) * a, torch.where(torch.rand(n) < 0.5, 1.0, -1.0))
    if torch.rand(()) < 0.25 * a:     # blurry / far-away webcam hand
        s = int(torch.randint(32, 72, ()))
        x = F.interpolate(F.interpolate(x, (s, s), mode="area"), (CLS_SIZE, CLS_SIZE), mode="bilinear")
    x = (1 - a) * normalize(x) + a * colour_noise(x)
    for i in torch.nonzero(torch.rand(n) < 0.2 * a).flatten().tolist():   # random erasing
        h, w = torch.randint(12, 32, (2,)).tolist()
        t, l = int(torch.randint(0, CLS_SIZE - h, ())), int(torch.randint(0, CLS_SIZE - w, ()))
        x[i, :, t:t + h, l:l + w] = torch.randn(3, 1, 1)
    return x


def plain(x):
    n = len(x)
    z = torch.zeros(n)
    return normalize(view(x, z, z + VIEW / CONTEXT, z, z, z + 1))


@torch.no_grad()
def evaluate(model, arr, idx, y):
    out = []
    for k in range(0, len(idx), 128):
        x = torch.from_numpy(arr[idx[k:k + 128]]).permute(0, 3, 1, 2)
        out.append(answer_probs(model(plain(x))))
    out, t = torch.cat(out), torch.from_numpy(y[idx])
    cm = np.zeros((4, 4), int)
    np.add.at(cm, (t.numpy(), out.argmax(1).numpy()), 1)
    rec = cm.diagonal() / cm.sum(1).clip(1)
    f1 = 2 * cm.diagonal() / (cm.sum(0) + cm.sum(1)).clip(1)
    return dict(loss=F.nll_loss(out.clamp_min(1e-7).log(), t).item(), acc=float(cm.trace() / cm.sum()),
                macro_f1=float(f1.mean()), recall=[round(float(r), 4) for r in rec], cm=cm.tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--per_epoch", type=int, default=12000)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--name", default="classifier")
    a = ap.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(4)
    arr = np.load(DATA / "processed" / "crops.npy", mmap_mode="r")
    meta = json.loads((DATA / "processed" / "crops.json").read_text())
    y = np.array([CLASSES.index(m["label"]) for m in meta])
    split = np.array([m["split"] for m in meta])
    raw = np.array([m["raw"] for m in meta])
    mask, clear = allowed_mask(raw), ~np.isin(raw, list(AMBIGUOUS))
    tr, va = np.flatnonzero(split == "train"), np.flatnonzero((split == "val") & clear)
    # fixed sample of training crops, measured like validation, to watch for overfitting
    probe = np.sort(np.random.default_rng(0).choice(tr[clear[tr]], min(len(va), 2000), replace=False))
    if a.smoke:
        va, probe = va[::10], probe[::10]
    weight = 1 / np.bincount(y[tr], minlength=4)[y[tr]]
    weight /= weight.sum()
    model = GestureNet().to(memory_format=torch.channels_last)
    ema, opt = EMA(model), make_optimizer(model, a.lr, 0.05)
    per = a.per_epoch // a.bs
    total = per * a.epochs
    ck, start, best, step = RUNS / a.name / "last.pt", 0, -1.0, 0
    if ck.exists():
        s = torch.load(ck, weights_only=True)
        model.load_state_dict(s["model"]); ema.model.load_state_dict(s["ema"]); opt.load_state_dict(s["opt"])
        ema.n, start, best, step = s["n"], s["epoch"], s["best"], s["step"]
        print("resume at epoch", start + 1)
    print(f"params {count_params(model):,}  train {len(tr)}  val {len(va)}  random initial weights", flush=True)
    for ep in range(start, a.epochs):
        model.train()
        torch.manual_seed(5000 + ep)
        t, tot = time.time(), 0.0
        order = np.random.default_rng(ep).choice(tr, per * a.bs, p=weight)   # equal share per class
        for k in range(per):
            idx = np.sort(order[k * a.bs:(k + 1) * a.bs])
            hard = min(1.0, step / (0.4 * total))
            x = augment(torch.from_numpy(arr[idx]).permute(0, 3, 1, 2), hard)
            lab, lab2, lam = torch.from_numpy(mask[idx]), None, 1.0
            if torch.rand(()) < 0.3 * hard:    # mixup: blend two images and their labels
                lam, perm = float(np.random.default_rng(step).beta(0.3, 0.3)), torch.randperm(len(x))
                x, lab2 = lam * x + (1 - lam) * x[perm], lab[perm]
            for g in opt.param_groups:
                g["lr"] = lr_at(step, total, a.lr, min(500, total // 5))
            out = model(x.contiguous(memory_format=torch.channels_last))
            loss = set_loss(out, lab).mean()
            if lab2 is not None:
                loss = lam * loss + (1 - lam) * set_loss(out, lab2).mean()
            if not torch.isfinite(loss):
                raise RuntimeError(f"loss is not finite at step {step}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            ema.update(model)
            step += 1
            tot += loss.item()
        m, p = evaluate(ema.model, arr, va, y), evaluate(ema.model, arr, probe, y)
        log_line(RUNS / a.name / "log.jsonl", dict(epoch=ep + 1, train_loss=tot / per, train_eval_loss=p["loss"], train_eval_acc=p["acc"],
                 val_loss=m["loss"], val_acc=m["acc"], val_f1=m["macro_f1"], val_recall=m["recall"], sec=round(time.time() - t)))
        if m["macro_f1"] > best:
            best = m["macro_f1"]
            save_atomic(ema.model.state_dict(), (RUNS if a.smoke else MODELS) / f"{a.name}.pt")
        save_atomic(dict(model=model.state_dict(), ema=ema.model.state_dict(), opt=opt.state_dict(),
                         n=ema.n, epoch=ep + 1, best=best, step=step), ck)


if __name__ == "__main__":
    main()
