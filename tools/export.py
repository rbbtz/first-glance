"""Shrinks the trained model for the browser and measures it on the designs held back for testing.

    pip install onnx onnxruntime
    python3 tools/export.py downloads/ueyes

Writes public/glance.onnx, src/proof.json and src/samples.json.
"""
import base64
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
from model import Glance, chance, even, match
from onnx import helper, numpy_helper
from train import GRID, SIZE, batch, fit, load


TRAINED = 1674  # Designs behind the published model. 150 more chose the best version, and 48 were missing from my first download.


class Whole(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, image, mask):
        s = self.net(image).masked_fill(mask < 0.5, -1e4)
        return torch.softmax(s.flatten(2), 2).view(1, 2, GRID, GRID)


def shrink(path):
    """Stores each weight in one byte. The browser turns them back into normal numbers when it loads the model."""
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    opts.optimized_model_filepath = "tidy.onnx"
    ort.InferenceSession(path, opts)
    m = onnx.load("tidy.onnx")
    user = {name: n.op_type for n in m.graph.node for name in n.input}
    keep, back = [], []
    for t in m.graph.initializer:
        a = numpy_helper.to_array(t)
        if a.dtype != np.float32 or a.size <= 500 or a.ndim != 4 or user[t.name] != "Conv":
            keep.append(t)
            continue
        scale = np.abs(a).max((1, 2, 3)) / 127 + 1e-12
        small = np.clip(np.round(a / scale[:, None, None, None]), -127, 127).astype(np.int8)
        parts = [small, scale.astype(np.float32), np.zeros(len(scale), np.int8)]
        names = [f"{t.name}_{k}" for k in ("small", "scale", "zero")]
        keep += [numpy_helper.from_array(p, n) for p, n in zip(parts, names)]
        back.append(helper.make_node("DequantizeLinear", names, [t.name], axis=0))
    nodes = back + list(m.graph.node)
    del m.graph.initializer[:], m.graph.node[:]
    m.graph.initializer.extend(keep)
    m.graph.node.extend(nodes)
    onnx.checker.check_model(m)
    onnx.save(m, "public/glance.onnx")


def packed(a):
    """A map as bytes from 0 to 255, ready to put in a JSON file."""
    return base64.b64encode(np.round(a / a.max() * 255).astype(np.uint8).tobytes()).decode()


def main(folder):
    net = Glance(pretrained=False)
    net.load_state_dict(torch.load("glance.pt"))
    torch.onnx.export(Whole(net.eval()), (torch.rand(1, 3, SIZE, SIZE), torch.ones(1, 1, GRID, GRID)), "full.onnx", input_names=["image", "mask"], output_names=["map"], opset_version=18, dynamo=False)
    shrink("full.onnx")
    run = ort.InferenceSession("public/glance.onnx")

    data = load(Path(folder))
    kinds, test = data[3], np.flatnonzero(data[4])
    train = np.flatnonzero(~data[4])
    # The fair thing to beat: where people usually look on this type of design, whatever is on it.
    usual = {k: even(*batch(data, train[kinds[train] == k])[1:]).mean(0, keepdim=True) for k in np.unique(kinds)}
    rows, shown = {"model": [], "usual": [], "perfect": []}, []
    for i in test:
        x, y, m = batch(data, np.array([i]))
        y, n = even(y, m), int(m.sum())
        model = torch.from_numpy(run.run(None, {"image": x.numpy(), "mask": m.numpy()})[0])
        for name, p in (("model", model), ("usual", even(usual[kinds[i]], m)), ("perfect", y)):
            row = match(p, y, m)[0].tolist()
            for c in (0, 1):
                guess, real = p[0, c].flatten(), y[0, c].flatten()
                held = real[guess.argsort(descending=True)[: n // 10]].sum().item()
                hit = guess.argmax().item() in set(real.argsort(descending=True)[: n // 10].tolist())
                row += [held, float(hit)]
            rows[name].append(row)
        shown.append((rows["model"][-1][1], kinds[i], model[0, 1].numpy(), y[0, 1].numpy(), m[0, 0].numpy()))
    score = {k: dict(zip(("match1", "match3", "held1", "hit1", "held3", "hit3"), np.mean(v, 0).round(4).tolist())) for k, v in rows.items()}
    examples = []
    for k in np.unique(kinds):
        group = sorted((s for s in shown if s[1] == k), key=lambda s: -s[0])
        for at in (0.1, 0.5, 0.9):  # A good one, a typical one and a poor one.
            s = group[int(at * (len(group) - 1))]
            ys, xs = np.nonzero(s[4])
            examples.append({"kind": str(k), "match": round(s[0], 2), "box": [int(xs.min()), int(ys.min()), int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1], "model": packed(s[2]), "real": packed(s[3])})
    Path("src/proof.json").write_text(json.dumps({"tested": len(test), "trained": TRAINED, "score": score, "examples": examples}, indent=1) + "\n")
    print(json.dumps(score, indent=1))

    out = {}
    for f in sorted(Path("public/samples").glob("*.jpg")):
        x, (bx, by, bw, bh) = fit(cv2.imread(str(f))[:, :, ::-1], SIZE, 127)
        mask = np.zeros((1, 1, GRID, GRID), np.float32)
        bx, by, bw, bh = (round(v * GRID / SIZE) for v in (bx, by, bw, bh))
        mask[0, 0, by : by + bh, bx : bx + bw] = 1
        p = run.run(None, {"image": (x.transpose(2, 0, 1)[None] / 255).astype(np.float32), "mask": mask})[0][0]
        out[f.stem] = [packed(p[0]), packed(p[1])]
    Path("src/samples.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
