"""Final test on people / photos never used for training, next to the old workshop CNN.

HaGRID test    : full webcam-like photos of people who are not in the training set
Roboflow val   : 100 photos from separate sources (single-gesture photos only)
Ambiguous      : sloppy paper / scissors (four fingers, two fingers together), reported on their own
Green screen   : the old workshop's own test set; the new models never saw this dataset
"""
import argparse
import importlib.util
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from PIL import Image

from common import DATA, RUNS
from pipeline import CLASSES, RPSPipeline
from prepare_data import AMBIGUOUS, LABEL


class OldCNN:
    """The NumPy CNN handed in for Mini Workshop 2, used exactly as its web tester did."""

    def __init__(self, folder):
        spec = importlib.util.spec_from_file_location("workshop_models", folder / "models.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["workshop_models"] = mod
        spec.loader.exec_module(mod)
        ds = json.loads((folder / "results" / "metrics_summary.json").read_text(encoding="utf-8"))["dataset"]
        self.mean, self.std = (np.array(ds[k], np.float32) for k in ("train_rgb_mean", "train_rgb_std"))
        self.net = mod.build_scratch_cnn(num_classes=3, seed=42)
        self.net.load_weights(folder / "models" / "cnn_best.npz")

    def predict(self, im):
        x = np.asarray(im.convert("RGB").resize((48, 32), Image.BILINEAR), np.float32) / 255
        x = ((x - self.mean) / self.std).transpose(2, 0, 1)[None].copy()
        return CLASSES[int(self.net.forward(x, training=False)[0].argmax())]


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = p + z * z / 2 / n, z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n)
    return [(c - h) / d, (c + h) / d]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workshop", type=Path, required=True, help="folder of Mini Workshop 2 (read only)")
    a = ap.parse_args()
    sets = {"hagrid": [], "ambiguous": [], "roboflow": [], "green_screen": []}
    other = []
    for f in json.loads((DATA / "processed" / "frames.json").read_text()):
        if f["split"] != "test":
            continue
        labs = {l[4:] if l.startswith("rps_") else LABEL.get(l) for l in f["labels"] if l != "no_gesture"}
        if len(labs) == 1:
            lab = labs.pop()
            if lab in CLASSES[:3]:
                sets["ambiguous" if AMBIGUOUS & set(f["labels"]) else f["source"]].append((DATA / f["path"], lab))
            elif lab == "none":
                other.append((DATA / f["path"], "none"))
    man = json.loads((a.workshop / "results" / "split_manifest.json").read_text(encoding="utf-8"))["splits"]["test"]
    sets["green_screen"] = [(a.workshop / it["path"], it["label_name"]) for it in man]

    new, old, report = RPSPipeline(), OldCNN(a.workshop), {}
    for name, items in {**sets, "other_gestures": other}.items():
        cm, cm_old, ms = Counter(), Counter(), []
        for p, lab in items:
            with Image.open(p) as im:
                im = im.convert("RGB")
            t = time.perf_counter()
            r = new.predict(im)
            ms.append((time.perf_counter() - t) * 1000)
            cm[(lab, r["label"] if r["hand"] else "no hand")] += 1
            cm_old[(lab, old.predict(im))] += 1
        n, k = len(items), sum(v for (t, p), v in cm.items() if t == p or (t == "none" and p == "no hand"))
        report[name] = dict(n=n, new_correct=k, new_acc=k / n, new_ci95=wilson(k, n), ms_median=float(np.median(ms)),
                            confusion={f"{t} -> {p}": v for (t, p), v in sorted(cm.items())})
        if name != "other_gestures":        # the old CNN has no "none" answer
            hit_old = sum(v for (t, p), v in cm_old.items() if t == p)
            report[name].update(old_correct=hit_old, old_acc=hit_old / n, old_ci95=wilson(hit_old, n),
                                old_confusion={f"{t} -> {p}": v for (t, p), v in sorted(cm_old.items())})
        print(name, json.dumps(report[name]), flush=True)
    (RUNS / "test_report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
