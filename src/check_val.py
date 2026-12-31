"""Whole pipeline on validation people: choose the detector threshold and zoom here, never on the test set."""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from PIL import Image

from common import DATA
from pipeline import CLASSES, RPSPipeline
from prepare_data import AMBIGUOUS, LABEL

items = []
for f in json.loads((DATA / "processed" / "frames.json").read_text()):
    if f["split"] == "val" and not AMBIGUOUS & set(f["labels"]):
        labs = {LABEL[l] for l in f["labels"] if l != "no_gesture"}
        if len(labs) == 1:
            items.append((f["path"], labs.pop()))
random.Random(0).shuffle(items)
items = items[:int(sys.argv[1]) if len(sys.argv) > 1 else 600]
pipe = RPSPipeline()
for zoom, thr in ((0, .35), (0, .4), (2.2, .25), (2.2, .35), (3, .25), (3, .35), (3, .45), (4, .35)):
    pipe.zoom = zoom
    pipe.threshold, ok, n, missed = thr, dict.fromkeys(CLASSES, 0), dict.fromkeys(CLASSES, 0), 0
    for p, lab in items:
        with Image.open(DATA / p) as im:
            r = pipe.predict(im)
        n[lab] += 1
        ok[lab] += r["label"] == lab
        missed += lab != "none" and not r["hand"]
    print("zoom", zoom, "threshold", thr, "mean recall %.4f" % (sum(ok[c] / n[c] for c in CLASSES) / 4), {c: f"{ok[c]}/{n[c]}" for c in CLASSES}, "no hand found:", missed, flush=True)
