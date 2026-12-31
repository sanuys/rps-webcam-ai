"""Convert the trained PyTorch weights to ONNX and check both give the same answer."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import onnx
import onnxruntime as ort
import torch

from common import MODELS
from models import CLS_SIZE, DET_SIZE, GestureNet, HandDetector

for name, net, size in (("detector", HandDetector(), DET_SIZE), ("classifier", GestureNet(), CLS_SIZE)):
    net.load_state_dict(torch.load(MODELS / f"{name}.pt", weights_only=True))
    net.eval()
    x = torch.randn(2, 3, size, size)
    path = MODELS / f"{name}.onnx"
    torch.onnx.export(net, (x,), str(path), input_names=["image"], output_names=["out"],
                      dynamic_shapes={"x": {0: torch.export.Dim("batch", min=1, max=64)}}, dynamo=True, external_data=False)
    m = onnx.load(path)     # the exporter stores debug notes with local file paths: remove them
    for part in (m, m.graph, *m.graph.node, *m.graph.input, *m.graph.output, *m.graph.value_info, *m.graph.initializer):
        part.ClearField("metadata_props")
        part.ClearField("doc_string")
    onnx.checker.check_model(m)
    onnx.save(m, path)
    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        for b in (1, 2):
            d = np.abs(s.run(None, {"image": x[:b].numpy()})[0] - net(x[:b]).numpy()).max()
            assert d < 1e-3, d
    print(name, "ok, largest difference", f"{d:.1e}", f"{path.stat().st_size / 1e6:.1f} MB")
