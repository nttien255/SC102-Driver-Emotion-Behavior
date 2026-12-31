"""Đọc annotation JSON của AIDE, nhãn và các cách chia dữ liệu."""
import csv
import json
from pathlib import Path

import numpy as np

from .config import CLASSES, LABELS_CSV, SPLITS, TASKS

N_KEYPOINTS = 136                                  # Halpe-136: 0–25 thân, 26–93 mặt, 94–114 tay trái, 115–135 tay phải
LABEL_KEY = {"emotion": "emotion_label", "behavior": "driver_behavior_label"}


def read_clip(path):
    """Một file JSON → (keypoint [T, 136, 3] gồm x, y, độ tin cậy; số người mỗi frame; nhãn). NaN = không thấy người."""
    ann = json.loads(Path(path).read_text(encoding="utf-8"))
    poses = ann.get("pose_list") or []
    kp = np.full((len(poses), N_KEYPOINTS, 3), np.nan, np.float32)
    n_people = np.zeros(len(poses), np.int16)
    for i, item in enumerate(poses):
        people = item.get("result") if isinstance(item, dict) else None
        if not isinstance(people, list) or not people:
            continue
        n_people[i] = len(people)
        k = people[0].get("keypoints")             # người đầu tiên trong danh sách, như loader của AIDE
        if isinstance(k, list) and len(k) == N_KEYPOINTS * 3:
            kp[i] = np.asarray(k, np.float32).reshape(N_KEYPOINTS, 3)
    labels = {t: str(ann.get(LABEL_KEY[t], "")).strip() for t in TASKS}
    labels["emotion"] = labels["emotion"].capitalize()
    return kp, n_people, labels


def load_labels():
    """→ (mã clip, {nhiệm vụ: chỉ số lớp}, phần train/val/test của cách chia chính thức); thứ tự theo mã clip."""
    with LABELS_CSV.open(encoding="utf-8") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["clip_id"]))
    ids = np.array([int(r["clip_id"]) for r in rows])
    y = {t: np.array([CLASSES[t].index(r[t]) for r in rows]) for t in TASKS}
    return ids, y, np.array([r["official"] for r in rows])


def load_split(name, ids, official):
    """→ (danh sách (train, val, test) theo từng vòng, nhóm video của từng clip).

    Với cách chia chính thức chỉ có một vòng; nhóm video khi đó lấy từ VG-4cam (dùng cho trọng số và khoảng tin cậy).
    """
    spec = json.loads((SPLITS / f"{'VG-4cam' if name == 'Official' else name}.json").read_text(encoding="utf-8"))
    group = np.array([spec["groups"][str(c)] for c in ids])
    if name == "Official":
        return [tuple(np.where(official == p)[0] for p in ("train", "val", "test"))], group
    fold = np.array([spec["folds"][str(c)] for c in ids])
    rounds = []
    for k in range(5):
        is_val = np.isin(group, spec["val_groups"][str(k)])
        rounds.append((np.where((fold != k) & ~is_val)[0], np.where((fold != k) & is_val)[0], np.where(fold == k)[0]))
    return rounds, group
