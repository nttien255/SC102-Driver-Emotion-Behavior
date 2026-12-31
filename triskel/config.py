"""Đường dẫn và hằng số dùng chung. Đổi thư mục dữ liệu bằng biến môi trường, không sửa code.

AIDE_ROOT      thư mục AIDE_Dataset đã giải nén (chứa annotation/ và 0001/incarframes/…)
TRISKEL_CACHE  nơi ghi file trung gian (đặc trưng, ảnh thu nhỏ)
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AIDE_ROOT = Path(os.environ.get("AIDE_ROOT", ROOT / "data/AIDE_Dataset"))
CACHE = Path(os.environ.get("TRISKEL_CACHE", ROOT / "cache"))

LABELS_CSV = ROOT / "splits/labels.csv"            # clip_id, emotion, behavior, official
SPLITS = ROOT / "splits"
PREDICTIONS = ROOT / "predictions"
RESULTS = ROOT / "results"
WEIGHTS = ROOT / "weights"                         # weights/<cách chia>/<mô hình>_<nhiệm vụ>_fold<k>[_seed<s>]

FEATURES = CACHE / "features.npz"
SKELETON16 = CACHE / "skeleton16.npz"
THUMBS = CACHE / "thumbs.npz"

CLASSES = {
    "emotion": ["Anxiety", "Peace", "Weariness", "Happiness", "Anger"],
    "behavior": ["Normal Driving", "Looking Around", "Making Phone", "Talking", "Body Movement", "Smoking",
                 "Dozing Off"],
}
TASKS = tuple(CLASSES)
SEEDS = (1, 2, 3)                                  # ba lần huấn luyện mạng đồ thị
SPLIT_NAMES = ("Official", "VG-4cam", "VG-2cam", "VG-2cam-93")   # VG-4cam là cách chia chính


def weight_file(folder, model, split, task, fold, seed=None):
    """Mạng đồ thị: file .pt, mỗi lần chạy một file. LR, HGB: file .joblib."""
    return folder / split / (f"{model}_{task}_fold{fold}" + (".joblib" if seed is None else f"_seed{seed}.pt"))
