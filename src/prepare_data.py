"""Turn the two raw datasets into training files.

data/processed/frames.json : every full frame + all hand boxes   (for HandDetector)
data/processed/crops.npy   : (N,136,136,3) uint8 hand crops        (for GestureNet)
data/processed/crops.json  : label / split / source of each crop

HaGRID is split by person (user_id), so nobody in val/test was seen in training.
"""
import hashlib
import json
import random
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = DATA / "processed"
CROP = 136          # stored crop size
CONTEXT = 1.7       # stored crop side = 1.7 x longest box side (room for rotation/zoom)

LABEL = {
    "fist": "rock",
    "palm": "paper", "stop": "paper", "stop_inverted": "paper", "four": "paper",
    "peace": "scissors", "peace_inverted": "scissors", "two_up": "scissors", "two_up_inverted": "scissors",
    # HaGRID's "rock" is the horns sign, not a fist
    "rock": "none", "call": "none", "dislike": "none", "like": "none", "mute": "none",
    "ok": "none", "one": "none", "three": "none", "three2": "none", "no_gesture": "none",
}
# sloppy versions of paper / scissors: used for training, reported separately in tests
AMBIGUOUS = {"four", "two_up", "two_up_inverted"}


def split_of(user_id):
    h = int(hashlib.sha256(user_id.encode()).hexdigest(), 16) % 100
    return "test" if h < 10 else "val" if h < 20 else "train"


def extract():
    dst = DATA / "hagrid"
    root = dst / "hagrid-sample-30k-384p"
    if not (root / ".done").exists():
        with zipfile.ZipFile(dst / "hagrid-sample-30k-384p.zip") as z:
            z.extractall(dst)
        (root / ".done").touch()
    return root


def load_hagrid(root):
    frames = []
    for ann in sorted((root / "ann_train_val").glob("*.json")):
        d = json.loads(ann.read_text())
        folder = root / "hagrid_30k" / f"train_val_{ann.stem}"
        for p in sorted(folder.glob("*.jpg")):
            a = d.get(p.stem)
            if a is None:
                continue
            frames.append(dict(path=str(p.relative_to(DATA)), boxes=a["bboxes"], labels=a["labels"],
                               split=split_of(a["user_id"]), source="hagrid", user=a["user_id"][:12]))
    return frames


def load_roboflow(root):
    names = ["rock", "paper", "scissors"]
    frames = []
    for part, split in (("train", "train"), ("val", "test")):
        for p in sorted((root / "images" / part).glob("*.jpg")):
            lab = root / "labels" / part / (p.stem + ".txt")
            boxes, labels = [], []
            for line in lab.read_text().splitlines():   # a missing label file is an error
                c, cx, cy, w, h = (float(v) for v in line.split()[:5])
                boxes.append([cx - w / 2, cy - h / 2, w, h])
                labels.append("rps_" + names[int(c)])
            frames.append(dict(path=str(p.relative_to(DATA)), boxes=boxes, labels=labels,
                               split=split, source="roboflow", user=""))
    return frames


def square_crop(im, cx, cy, side, size):
    b = (round(cx - side / 2), round(cy - side / 2), round(cx + side / 2), round(cy + side / 2))
    return im.crop(b).resize((size, size), Image.BILINEAR, reducing_gap=2.0)


def overlap(a, b):
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    return ix * iy / max(1e-9, min(a[2] * a[3], b[2] * b[3]))


def crops_of(job):
    i, f = job
    rng = random.Random(i)
    with Image.open(DATA / f["path"]) as im:
        im = im.convert("RGB")
    W, H = im.size
    out = []
    for (x, y, w, h), lab in zip(f["boxes"], f["labels"]):
        y_name = lab[4:] if lab.startswith("rps_") else LABEL[lab]
        if lab == "no_gesture" and rng.random() > 0.25:   # idle hands: keep a quarter
            continue
        side = max(w * W, h * H)
        if side < 14:
            continue
        out.append((square_crop(im, (x + w / 2) * W, (y + h / 2) * H, side * CONTEXT, CROP),
                    y_name, lab))
    if f["source"] == "hagrid" and rng.random() < 0.05:   # background / faces, no hand
        for _ in range(10):
            s = rng.uniform(0.12, 0.4)
            b = [rng.uniform(0, 1 - s), rng.uniform(0, 1 - s), s, s]
            if all(overlap(b, o) < 0.05 for o in f["boxes"]):
                out.append((square_crop(im, (b[0] + s / 2) * W, (b[1] + s / 2) * H, s * max(W, H), CROP),
                            "none", "background"))
                break
    return [(np.asarray(c), dict(label=n, raw=r, split=f["split"], source=f["source"], frame=i)) for c, n, r in out]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frames = load_hagrid(extract()) + load_roboflow(DATA / "roboflow")
    users = {s: {f["user"] for f in frames if f["split"] == s and f["source"] == "hagrid"} for s in ("train", "val", "test")}
    assert not (users["train"] & users["test"] or users["train"] & users["val"] or users["val"] & users["test"])
    print("people per split", {k: len(v) for k, v in users.items()})
    print("frames", Counter((f["source"], f["split"]) for f in frames))
    (OUT / "frames.json").write_text(json.dumps(frames))

    parts, meta = [], []
    for src in ("hagrid", "roboflow"):      # each source is cached: delete part_*.npy to rebuild
        npy, js = OUT / f"part_{src}.npy", OUT / f"part_{src}.json"
        if not js.exists():
            ims, ms = [], []
            jobs = [(i, f) for i, f in enumerate(frames) if f["source"] == src]
            with ThreadPoolExecutor(6) as ex:
                for res in ex.map(crops_of, jobs):
                    ims += [r[0] for r in res]
                    ms += [r[1] for r in res]
            np.save(npy, np.stack(ims))
            js.write_text(json.dumps(ms))
        parts.append(np.load(npy, mmap_mode="r"))
        meta += json.loads(js.read_text())
    arr = np.lib.format.open_memmap(OUT / "crops.npy", "w+", np.uint8, (len(meta), CROP, CROP, 3))
    k = 0
    for part in parts:
        for j in range(0, len(part), 1000):
            arr[k + j:k + j + len(part[j:j + 1000])] = part[j:j + 1000]
        k += len(part)
    assert k == len(meta)
    arr.flush()
    (OUT / "crops.json").write_text(json.dumps(meta))
    for s in ("train", "val", "test"):
        print(s, dict(Counter(m["source"] + ":" + m["label"] for m in meta if m["split"] == s)))


if __name__ == "__main__":
    main()
