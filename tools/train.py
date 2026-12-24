"""Trains the attention model on UEyes and saves glance.pt.

    pip install torch timm numpy opencv-python-headless
    python3 tools/train.py downloads/ueyes

Get UEyes from https://zenodo.org/records/8010312 (Jiang et al., 2023, CC BY 4.0) and unpack it first.
The folder should hold image_types.csv, images and saliency_maps. It takes about an hour on two processor cores.
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from model import Glance, chance, even, match

SIZE, GRID = 288, 72


def fit(im, size, fill):
    """Shrinks a picture to fit a square and pads the rest."""
    h, w = im.shape[:2]
    k = size / max(h, w)
    nw, nh = max(1, round(w * k)), max(1, round(h * k))
    out = np.full((size, size) + im.shape[2:], fill, im.dtype)
    y, x = (size - nh) // 2, (size - nw) // 2
    out[y : y + nh, x : x + nw] = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
    return out, (x, y, nw, nh)


def load(folder):
    """Returns pictures, measured maps, masks, design types and which ones are held back for testing."""
    X, Y, M, kind, test = [], [], [], [], []
    for r in list(csv.reader(open(folder / "image_types.csv"), delimiter=";"))[1:]:
        im = cv2.imread(str(folder / "images" / r[0]))
        maps = [cv2.imread(str(folder / f"saliency_maps/heatmaps_{s}s" / r[0]), 0) for s in (1, 3)]
        if im is None or any(m is None for m in maps):
            continue
        x, box = fit(im[:, :, ::-1], SIZE, 127)
        X.append(x)
        Y.append(np.stack([fit(cv2.resize(m, (im.shape[1], im.shape[0])), GRID, 0)[0] for m in maps]))
        mask = np.zeros((GRID, GRID), np.uint8)
        bx, by, bw, bh = (round(v * GRID / SIZE) for v in box)
        mask[by : by + bh, bx : bx + bw] = 1
        M.append(mask)
        kind.append(r[1])
        test.append(r[3] != "Train")
    return np.stack(X), np.stack(Y), np.stack(M), np.array(kind), np.array(test)


def batch(data, i):
    X, Y, M = data[:3]
    return torch.from_numpy(X[i]).permute(0, 3, 1, 2).float() / 255, torch.from_numpy(Y[i]).float(), torch.from_numpy(M[i])[:, None].float()


def vary(x, y, m):
    """Small changes in color, size and position, so the model does not memorize the pictures."""
    n = len(x)
    x = (x * (1 + (torch.rand(n, 1, 1, 1) - 0.5) * 0.3) + (torch.rand(n, 3, 1, 1) - 0.5) * 0.08).clamp(0, 1)
    a = torch.zeros(n, 2, 3)
    a[:, 0, 0] = a[:, 1, 1] = 1 / (0.96 + torch.rand(n) * 0.16)
    a[:, :, 2] = (torch.rand(n, 2) - 0.5) * 0.12

    def move(t, mode, edge):
        return F.grid_sample(t, F.affine_grid(a, t.shape, align_corners=False), mode=mode, padding_mode=edge, align_corners=False)

    return move(x, "bilinear", "border"), move(y, "bilinear", "zeros"), (move(m, "nearest", "zeros") > 0).float()


def surprise(p, y):
    return (y * torch.log(y / (p + 1e-9) + 1e-9)).sum((2, 3))


def main(folder, epochs=18, size=16):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    data = load(Path(folder))
    train = np.flatnonzero(~data[4])
    rng.shuffle(train)
    check, train = train[:150], train[150:]
    net, slow = Glance(), Glance(pretrained=False)
    slow.load_state_dict(net.state_dict())
    old = list(net.b.parameters())
    new = [p for p in net.parameters() if not any(p is q for q in old)]
    opt = torch.optim.AdamW([{"params": old}, {"params": new}], weight_decay=2e-2)
    steps = len(train) // size
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, [2.5e-4, 2e-3], total_steps=epochs * steps, pct_start=0.12)
    best = 0
    for e in range(epochs):
        net.train()
        rng.shuffle(train)
        for j in range(steps):
            x, y, m = batch(data, np.sort(train[j * size : j * size + size]))
            if rng.random() < 0.85:
                x, y, m = vary(x, y, m)
            y, p = even(y, m), chance(net(x), m)
            loss = surprise(p, y).mean() + (1 - match(p, y, m)).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2)
            opt.step()
            plan.step()
            # A running average of the network is steadier than the network itself.
            k = min(0.995, (e * steps + j + 1) / (e * steps + j + 10))
            with torch.no_grad():
                for a, b in zip(slow.state_dict().values(), net.state_dict().values()):
                    a.copy_(a * k + b * (1 - k) if a.dtype.is_floating_point else b)
        slow.eval()
        with torch.no_grad():
            scores = [match(chance(slow(x), m), even(y, m), m) for x, y, m in (batch(data, check[i : i + 32]) for i in range(0, len(check), 32))]
        now = torch.cat(scores).mean(0)
        print(e, [round(v, 3) for v in now.tolist()], flush=True)
        if now.mean() > best:
            best = now.mean()
            torch.save(slow.state_dict(), "glance.pt")


if __name__ == "__main__":
    main(sys.argv[1])
