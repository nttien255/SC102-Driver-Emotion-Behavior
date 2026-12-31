"""Bước 2. Ảnh của bốn camera → nhóm video và 5 fold (đã có sẵn kết quả trong splits/; chạy lại để kiểm chứng).

    python scripts/2_build_video_groups.py --split VG-4cam            so với splits/VG-4cam.json
    python scripts/2_build_video_groups.py --split VG-4cam --write    ghi đè splits/VG-4cam.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from triskel import config as C, data, video_groups as V  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--split", default="VG-4cam", choices=C.SPLIT_NAMES[1:])
ap.add_argument("--groups-only", action="store_true", help="chỉ dựng nhóm video, không tìm lại 5 fold")
ap.add_argument("--write", action="store_true")
a = ap.parse_args()
ids, y, _ = data.load_labels()
if not C.THUMBS.exists():
    C.CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(C.THUMBS, clip_ids=ids, T=V.read_thumbs(C.AIDE_ROOT, ids))
z = np.load(C.THUMBS)
assert (z["clip_ids"] == ids).all()
group, threshold = V.build_groups(z["T"], a.split)
print(f"{a.split}: {group.max() + 1} nhóm video, nhóm lớn nhất {np.bincount(group).max()} clip"
      + (f", ngưỡng camera trái/phải {threshold:.3f}" if threshold else ""))
path = C.SPLITS / f"{a.split}.json"
old = json.loads(path.read_text(encoding="utf-8"))
print("Nhóm video trùng với file đã nộp:", all(old["groups"][str(c)] == g for c, g in zip(ids, group.tolist())))
if not a.groups_only:
    fold, val = V.assign_folds(group, [y[t] for t in C.TASKS], [len(C.CLASSES[t]) for t in C.TASKS])
    print("Fold trùng với file đã nộp:", all(old["folds"][str(c)] == f for c, f in zip(ids, fold.tolist())),
          "| val trùng:", old["val_groups"] == val, "| cỡ fold", np.bincount(fold).tolist())
    if a.write:
        path.write_text(json.dumps(dict(groups={str(c): g for c, g in zip(ids, group.tolist())},
                                        folds={str(c): f for c, f in zip(ids, fold.tolist())}, val_groups=val), indent=0),
                        encoding="utf-8")
