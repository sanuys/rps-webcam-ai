"""Camera frame -> hand box -> gesture.  Used by both the web app and the evaluation."""
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

MODELS = Path(__file__).resolve().parents[1] / "models"
CLASSES = ["rock", "paper", "scissors", "none"]
FINE_TO_ANSWER = np.array([0, 1, 1, 1, 1, 2, 2, 2, 2] + [3] * 11)   # same order as models.FINE
DET_SIZE, STRIDE, CLS_SIZE, VIEW = 192, 8, 96, 1.3


def _session(path):
    o = ort.SessionOptions()
    o.intra_op_num_threads = 4
    return ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])


def _tensor(im):
    x = np.asarray(im, np.float32).transpose(2, 0, 1)[None]
    return (x / 255 - 0.5) / 0.25


def _square(im, cx, cy, side, size):
    x0, y0, side = round(cx - side / 2), round(cy - side / 2), max(8, round(side))
    return im.crop((x0, y0, x0 + side, y0 + side)).resize((size, size), Image.BILINEAR), x0, y0, side


class RPSPipeline:
    def __init__(self, models=MODELS, threshold=0.35, zoom=2.2):
        self.det = _session(Path(models) / "detector.onnx")
        self.cls = _session(Path(models) / "classifier.onnx")
        self.threshold, self.zoom = threshold, zoom      # zoom=0 turns the second look off

    def find_hands(self, im, k=5, area=None):
        """-> list of (score, cx, cy, w, h) in image pixels, best first.  area = (cx, cy, side) to search."""
        W, H = im.size
        small, x0, y0, side = _square(im, *(area or (W / 2, H / 2, max(W, H))), DET_SIZE)
        out = self.det.run(None, {"image": _tensor(small)})[0][0]
        heat = 1 / (1 + np.exp(-out[0]))
        pad = np.pad(heat, 1)
        peak = np.max([np.roll(pad, (a, b), (0, 1)) for a in (-1, 0, 1) for b in (-1, 0, 1)], 0)[1:-1, 1:-1]
        heat = np.where(peak == heat, heat, 0)
        g, s, hands = heat.shape[1], side / DET_SIZE, []
        for i in np.argsort(-heat.ravel())[:k]:
            y, x = divmod(int(i), g)
            if heat[y, x] < self.threshold:
                break
            ox, oy, lw, lh = out[1:, y, x]
            w, h = np.exp(np.clip([lw, lh], -3, 4)) * STRIDE * s
            hands.append((float(heat[y, x]), float((x + ox) * STRIDE * s + x0), float((y + oy) * STRIDE * s + y0), float(w), float(h)))
        return hands

    def look_again(self, im, hand):
        """Zoom in on a found hand and detect again: tighter box, and false alarms lose score."""
        score, cx, cy, w, h = hand
        size = max(w, h)
        near = [d for d in self.find_hands(im, area=(cx, cy, self.zoom * size))
                if abs(d[1] - cx) < 0.6 * size and abs(d[2] - cy) < 0.6 * size]
        if not near:
            return None
        return (float(np.sqrt(score * near[0][0])), *near[0][1:])

    def classify(self, im, cx, cy, w, h):
        """Probabilities of the 4 answers, averaged over the crop and its mirror image."""
        x = _tensor(_square(im, cx, cy, max(w, h) * VIEW, CLS_SIZE)[0])
        z = self.cls.run(None, {"image": np.concatenate([x, x[..., ::-1]]).astype(np.float32)})[0]
        p = np.exp(z - z.max(1, keepdims=True))
        p = (p / p.sum(1, keepdims=True)).mean(0)
        return np.bincount(FINE_TO_ANSWER, weights=p, minlength=4)

    def predict(self, im):
        """One answer per frame.  With several hands, prefer a clear gesture on a large hand."""
        im = im.convert("RGB")
        best = None
        hands = self.find_hands(im)[:3]
        if self.zoom:
            hands = [d for d in (self.look_again(im, h) for h in hands) if d]
        for score, cx, cy, w, h in hands:
            p = self.classify(im, cx, cy, w, h)
            rank = score * (1 - p[3]) * np.sqrt(w * h)
            if best is None or rank > best[0]:
                best = (rank, dict(hand=True, score=score, box=[cx - w / 2, cy - h / 2, w, h],
                                   label=CLASSES[int(p.argmax())], probs=[float(v) for v in p]))
        return best[1] if best else dict(hand=False, label="none", probs=[0, 0, 0, 1])
