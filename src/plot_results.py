"""Draw the figures in docs/ from the training logs and the test report."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, INK, SOFT = "#257de0", "#f47230", "#191919", "#666666"
plt.rcParams.update({"font.family": "Leelawadee UI", "font.size": 11, "text.color": INK, "axes.labelcolor": SOFT,
                     "xtick.color": SOFT, "ytick.color": SOFT, "axes.edgecolor": "#cccccc", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True, "grid.color": "#ececec"})


def log(name):
    return [json.loads(l) for l in open(ROOT / "runs" / name / "log.jsonl", encoding="utf-8")]


c, d = log("classifier"), log("detector")
ep = [r["epoch"] for r in c]
fig, ax = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
ax[0].plot(ep, [r["train_eval_loss"] for r in c], color=BLUE, lw=2, label="ภาพที่ใช้เทรน")
ax[0].plot(ep, [r["val_loss"] for r in c], color=ORANGE, lw=2, label="validation (คนที่ไม่เคยเห็น)")
ax[0].set(title="Loss ของตัวจำแนกท่า (ต่ำ = ดี)", xlabel="epoch", ylim=(0, None))
ax[0].legend(frameon=False)
ax[1].plot(ep, [r["val_f1"] for r in c], color=BLUE, lw=2)
b = max(c, key=lambda r: r["val_f1"])
ax[1].plot(b["epoch"], b["val_f1"], "o", color=BLUE, ms=8)
ax[1].annotate(f"ดีที่สุด {b['val_f1']:.3f} (epoch {b['epoch']})", (b["epoch"], b["val_f1"]), (0, -22), textcoords="offset points", ha="center")
ax[1].set(title="Macro F1 บน validation", xlabel="epoch", ylim=(0.8, 1))
fig.savefig(ROOT / "docs" / "classifier_training.png", dpi=130)

fig, ax = plt.subplots(figsize=(6.5, 4), layout="constrained")
ax.plot([r["epoch"] for r in d], [r["ap50"] for r in d], color=BLUE, lw=2, marker="o", ms=5)
b = max(d, key=lambda r: r["ap50"])
ax.annotate(f"ดีที่สุด {b['ap50']:.3f}", (b["epoch"], b["ap50"]), (0, 10), textcoords="offset points", ha="center")
ax.set(title="AP50 ของตัวหามือบน validation", xlabel="epoch", ylim=(0.4, 1))
fig.savefig(ROOT / "docs" / "detector_training.png", dpi=130)

rep = json.loads((ROOT / "runs" / "test_report.json").read_text())
names = {"hagrid": "คนที่ไม่เคยเห็น ห้องจริง", "ambiguous": "ท่าที่กำกวม", "roboflow": "ภาพจากแหล่งอื่น",
         "green_screen": "ภาพฉากเขียว", "other_gestures": "ท่าอื่น (ต้องตอบว่าไม่ใช่)"}
names = {k: n for k, n in names.items() if k in rep}
fig, ax = plt.subplots(figsize=(8.5, 4), layout="constrained")
for i, k in enumerate(names):
    v = rep[k]["acc"] * 100
    ax.barh(i, v, 0.5, color=BLUE)
    ax.text(v + 1, i, f"{v:.1f}%", va="center")
ax.set_yticks(range(len(names)), [f"{n}\n{rep[k]['n']:,} ภาพ" for k, n in names.items()])
ax.set(title="ทายถูกกี่เปอร์เซ็นต์ ในแต่ละชุดทดสอบ", xlim=(0, 110))
ax.invert_yaxis()
ax.grid(axis="y", visible=False)
fig.savefig(ROOT / "docs" / "test_results.png", dpi=130)
