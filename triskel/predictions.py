"""Đọc và ghi xác suất dự đoán: predictions/<mô hình>_<cách chia>.csv, mỗi dòng một clip của một lần chạy."""
import csv

import numpy as np

from .config import CLASSES, PREDICTIONS

DIGITS = 6


def _read(path):
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as f:
        return {(r["task"], int(r["seed"]), int(r["clip_id"])): [float(v) for v in r["prob"].split()] for r in csv.DictReader(f)}


def update(folder, model, split, task, seed, clip_ids, prob, digits=DIGITS):
    path = folder / f"{model}_{split}.csv"
    rows = _read(path)
    for c, p in zip(clip_ids, prob):
        rows[(task, int(seed), int(c))] = p
    folder.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["task", "seed", "clip_id", "prob"])
        for (t, s, c), p in sorted(rows.items()):
            w.writerow([t, s, c, " ".join(f"{v:.{digits}g}" for v in p)])


def load(model, split, ids, task, folder=PREDICTIONS):
    """→ {lần chạy: xác suất [N, K]}; clip không thuộc phần kiểm tra (chỉ có ở cách chia chính thức) là NaN."""
    pos = {int(c): i for i, c in enumerate(ids)}
    out = {}
    for (t, s, c), p in _read(folder / f"{model}_{split}.csv").items():
        if t == task:
            out.setdefault(s, np.full((len(ids), len(CLASSES[task])), np.nan))[pos[c]] = p
    if not out:
        raise SystemExit(f"Thiếu xác suất của {model} trên {split}: chạy scripts/3 hoặc scripts/4 trước.")
    return out
