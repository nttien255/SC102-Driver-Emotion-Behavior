"""Bước 3. Huấn luyện mạng đồ thị (GPU, khoảng 6 phút mỗi lần chạy) → predictions/<mô hình>_<cách chia>.csv và weights/

    python scripts/3_train_graph_network.py --model UbH-GCN-MT --split VG-4cam                 đủ 5 vòng × 3 lần chạy
    python scripts/3_train_graph_network.py --model UbH-GCN --split VG-4cam --fold 0 --seed 1  một lần chạy (fold 0 là Vòng 1)

UbH-GCN: mỗi nhiệm vụ một mạng. UbH-GCN-MT: một mạng, hai đầu ra. Xác suất của lần chạy đã có trong file sẽ được thay mới.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from triskel import config as C, data, predictions  # noqa: E402
from triskel.graph_net import train  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--model", default="UbH-GCN-MT", choices=["UbH-GCN", "UbH-GCN-MT"])
ap.add_argument("--split", default="VG-4cam", choices=C.SPLIT_NAMES)
ap.add_argument("--fold", type=int, help="bỏ trống = mọi vòng; đánh số từ 0 (0 là Vòng 1)")
ap.add_argument("--seed", type=int, help="bỏ trống = 1, 2, 3")
ap.add_argument("--out", type=Path, default=C.PREDICTIONS)
ap.add_argument("--weights", type=Path, default=C.WEIGHTS)
a = ap.parse_args()
ids, y, official = data.load_labels()
rounds, _ = data.load_split(a.split, ids, official)
z = np.load(C.SKELETON16)
assert (z["clip_ids"] == ids).all()
groups_of_tasks = [list(C.TASKS)] if a.model == "UbH-GCN-MT" else [[t] for t in C.TASKS]
(a.weights / a.split).mkdir(parents=True, exist_ok=True)
for seed in ([a.seed] if a.seed else C.SEEDS):
    for k in ([a.fold] if a.fold is not None else range(len(rounds))):
        tr, va, te = rounds[k]
        for tasks in groups_of_tasks:
            print(f"{a.model} | {a.split} vòng {k + 1} | lần chạy {seed} | {' + '.join(tasks)}", flush=True)
            best = train(z["X"], {t: y[t] for t in tasks}, tr, va, te, seed)
            for t in tasks:
                torch.save(best[t]["state"], C.weight_file(a.weights, a.model, a.split, t, k, seed))
                predictions.update(a.out, a.model, a.split, t, seed, ids[te], best[t]["prob"])
                acc = 100 * (best[t]["prob"].argmax(1) == y[t][te]).mean()
                print(f"  {t}: chọn epoch {best[t]['epoch']}, Accuracy phần kiểm tra {acc:.2f}", flush=True)
