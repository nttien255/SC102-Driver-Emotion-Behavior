"""Bước 1. Annotation JSON của AIDE → 244 đặc trưng tóm tắt và khung xương 16 × 14 (khoảng 3 phút, CPU).

    python scripts/1_prepare_features.py
"""
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from triskel import config as C, data, features as F  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore", category=RuntimeWarning)
ids, y, _ = data.load_labels()
basic, hand_head, skel = [], [], []
for i, c in enumerate(ids):
    kp, n_people, labels = data.read_clip(C.AIDE_ROOT / "annotation" / f"{c:04d}.json")
    for t in C.TASKS:
        assert labels[t] == C.CLASSES[t][y[t][i]], f"clip {c}: nhãn {t} khác splits/labels.csv"
    basic.append(F.basic_features(kp, n_people))
    hand_head.append(F.hand_head_features(kp))
    skel.append(F.skeleton16(kp))
    if (i + 1) % 500 == 0:
        print(f"  {i + 1}/{len(ids)} clip", flush=True)
C.CACHE.mkdir(parents=True, exist_ok=True)
np.savez_compressed(C.FEATURES, clip_ids=ids, basic=np.vstack(basic), hand_head=np.vstack(hand_head))
np.savez_compressed(C.SKELETON16, clip_ids=ids, X=np.stack(skel))
print(f"Đã ghi {C.FEATURES} ({np.vstack(basic).shape[1]} + {np.vstack(hand_head).shape[1]} đặc trưng) và {C.SKELETON16}")
