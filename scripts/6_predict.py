"""Bước 6. Nạp trọng số đã huấn luyện trong weights/ và dự đoán, không huấn luyện lại (CPU là đủ).

    python scripts/6_predict.py --clip 690 1141           dự đoán vài clip từ annotation/<mã clip>.json của AIDE
    python scripts/6_predict.py --check                   dự đoán lại mọi clip kiểm tra, so với predictions/ (cần bước 1)
    python scripts/6_predict.py --check --model TriSkel-HGB --task emotion

Mỗi clip được dự đoán bằng trọng số của vòng mà clip đó nằm trong phần kiểm tra, nên mô hình chưa từng học clip này.
"""
import argparse
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from triskel import classical, config as C, data, features as F, predictions  # noqa: E402
from triskel.fusion import fuse  # noqa: E402
from triskel.graph_net import UbHGCN, predict_proba  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore", category=RuntimeWarning)
TABLE_MODELS, GRAPH_MODELS = ("LR", "HGB", "TriSkel-LR", "TriSkel-HGB"), ("UbH-GCN", "UbH-GCN-MT")


def predict(model, split, task, fold, seed, table, skeleton):
    """table [N, 244], skeleton [N, 3, 16, 14] → xác suất [N, K]."""
    path = C.weight_file(C.WEIGHTS, model, split, task, fold, seed if model in GRAPH_MODELS else None)
    if not path.exists():
        raise SystemExit(f"Thiếu {path}: tải thư mục weights/ hoặc chạy scripts/3 và scripts/4.")
    if model in GRAPH_MODELS:
        net = UbHGCN(list(C.TASKS) if model == "UbH-GCN-MT" else [task])
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return predict_proba(net, torch.from_numpy(skeleton))[task]
    return joblib.load(path).predict_proba(table if model.startswith("TriSkel-") else table[:, :196])


def show_clip(clip, a, ids, Y, rounds, group):
    i = int(np.flatnonzero(ids == clip)[0])
    k = next(k for k, (_, _, te) in enumerate(rounds) if i in te)
    kp, n_people, _ = data.read_clip(C.AIDE_ROOT / "annotation" / f"{clip:04d}.json")
    table, skeleton = np.hstack([F.basic_features(kp, n_people), F.hand_head_features(kp)])[None], F.skeleton16(kp)[None]
    print(f"Clip {clip} (vòng {k + 1} của {a.split}, mạng đồ thị lần chạy {a.seed})")
    for t in C.TASKS:
        tr, names = rounds[k][0], C.CLASSES[t]
        pi_w, pi = classical.class_priors(Y[t][tr], group[tr], len(names))
        p = [predict(m, a.split, t, k, a.seed, table, skeleton) for m in ("TriSkel-HGB", "TriSkel-LR", "UbH-GCN-MT")]
        score = fuse(p, [pi_w, pi_w, pi])[0]
        print(f"  {t:8s} → {names[score.argmax()]} (nhãn thật: {names[Y[t][i]]}) | "
              + ", ".join(f"{n} {v:.2f}" for n, v in sorted(zip(names, score), key=lambda x: -x[1])[:3]))


def check(a, ids, rounds):
    """Xác suất tính lại từ trọng số phải trùng predictions/ (sai số làm tròn, khác biệt CPU/GPU)."""
    z, s16 = np.load(C.FEATURES), np.load(C.SKELETON16)
    assert (z["clip_ids"] == ids).all() and (s16["clip_ids"] == ids).all()
    table = np.hstack([z["basic"], z["hand_head"]])
    for m in a.model:
        for t in a.task:
            gap, flips, n = 0.0, 0, 0
            stored = predictions.load(m, a.split, ids, t)
            for seed, q in stored.items():
                for k in a.fold:
                    te = rounds[k][2]
                    p = predict(m, a.split, t, k, seed, table[te], s16["X"][te])
                    gap, flips, n = max(gap, np.abs(p - q[te]).max()), flips + (p.argmax(1) != q[te].argmax(1)).sum(), n + len(te)
            print(f"{m:11s} {t:8s} lệch xác suất lớn nhất {gap:.4f}, đổi câu trả lời {flips}/{n}", flush=True)


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--clip", type=int, nargs="+", default=[], help="mã clip của AIDE")
ap.add_argument("--check", action="store_true")
ap.add_argument("--split", default="VG-4cam", choices=C.SPLIT_NAMES[1:])
ap.add_argument("--seed", type=int, default=1, choices=C.SEEDS, help="lần chạy của mạng đồ thị khi dùng --clip")
ap.add_argument("--model", nargs="+", default=[*TABLE_MODELS, *GRAPH_MODELS], choices=[*TABLE_MODELS, *GRAPH_MODELS])
ap.add_argument("--fold", type=int, nargs="+", default=list(range(5)), choices=range(5), help="các vòng cần so khi dùng --check")
ap.add_argument("--task", nargs="+", default=list(C.TASKS), choices=C.TASKS)
args = ap.parse_args()
if not args.clip and not args.check:
    ap.error("cần --clip hoặc --check")
clip_ids, labels, official = data.load_labels()
split_rounds, video_group = data.load_split(args.split, clip_ids, official)
for c in args.clip:
    show_clip(c, args, clip_ids, labels, split_rounds, video_group)
if args.check:
    check(args, clip_ids, split_rounds)
