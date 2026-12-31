"""Bước 4. Huấn luyện các mô hình trên đặc trưng tóm tắt (chỉ CPU) → predictions/ và weights/

    python scripts/4_train_classical_models.py                          bốn cách chia, dùng một nửa số nhân
    python scripts/4_train_classical_models.py --split VG-4cam --jobs 4

Baseline LR, RF, HGB: 196 đặc trưng cơ bản, học trên huấn luyện + val (không cần val).
Thành phần của TriSkel (TriSkel-HGB, TriSkel-LR): 244 đặc trưng, học trên huấn luyện, có trọng số nhóm video và lớp.
RF không lưu trọng số vì nặng (khoảng 12 MB mỗi mô hình) và chỉ là baseline.
HGB và RF: mỗi mô hình một tiến trình một luồng (với vài nghìn clip, nhanh hơn nhiều so với một mô hình nhiều luồng).
LR: chạy lần lượt với số luồng mặc định; số luồng khác nhau làm macro-F1 của LR và TriSkel lệch tối đa khoảng 0,1 điểm.
"""
import argparse
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from triskel import classical as M, config as C, data, predictions  # noqa: E402

MODELS = [("HGB", 1), ("TriSkel-HGB", 1), ("LR", 1), ("TriSkel-LR", 1)] + [("RF", s) for s in C.SEEDS]   # RF: ba lần chạy
_cache = {}


def fit_one(split, task, k, model, seed, weights):
    """Huấn luyện một mô hình ở vòng k, lưu trọng số → (chỉ số clip kiểm tra, xác suất)."""
    if not _cache:
        ids, y, official = data.load_labels()
        z = np.load(C.FEATURES)
        assert (z["clip_ids"] == ids).all()
        _cache.update(ids=ids, y=y, official=official, basic=z["basic"], full=np.hstack([z["basic"], z["hand_head"]]))
    y = _cache["y"][task]
    rounds, group = data.load_split(split, _cache["ids"], _cache["official"])
    tr, va, te = rounds[k]
    if model.startswith("TriSkel-"):
        X, w = _cache["full"], M.group_class_weights(y[tr], group[tr])
        m = (M.boosted_trees().fit(X[tr], y[tr], sample_weight=w) if model == "TriSkel-HGB"
             else M.logistic().fit(X[tr], y[tr], logisticregression__sample_weight=w))
    else:
        X, fit = _cache["basic"], np.sort(np.concatenate([tr, va]))
        m = {"HGB": M.boosted_trees, "LR": lambda: M.logistic("balanced"), "RF": lambda: M.random_forest(41 + seed)}[model]()
        m.fit(X[fit], y[fit])
    if model != "RF":
        joblib.dump(m, C.weight_file(weights, model, split, task, k), compress=3)
    return te, m.predict_proba(X[te])


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", nargs="+", default=list(C.SPLIT_NAMES), choices=C.SPLIT_NAMES)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--models", nargs="+", default=list(dict(MODELS)), choices=list(dict(MODELS)))
    ap.add_argument("--out", type=Path, default=C.PREDICTIONS)
    ap.add_argument("--weights", type=Path, default=C.WEIGHTS)
    a = ap.parse_args()
    ids, _, official = data.load_labels()
    n_rounds = {s: len(data.load_split(s, ids, official)[0]) for s in a.split}
    t0 = time.time()
    with ProcessPoolExecutor(a.jobs, initializer=threadpool_limits, initargs=(1,)) as ex:
        for s in a.split:
            (a.weights / s).mkdir(parents=True, exist_ok=True)
            jobs = [(s, t, k, m, seed) for m, seed in MODELS if m in a.models for t in reversed(C.TASKS) for k in range(n_rounds[s])]
            got = defaultdict(list)
            for j in (j for j in jobs if "LR" in j[3]):
                got[j[1], j[3], j[4]].append(fit_one(*j, a.weights))
            fut = {ex.submit(fit_one, *j, a.weights): j for j in jobs if "LR" not in j[3]}
            for n, f in enumerate(as_completed(fut), 1):
                _, t, _, m, seed = fut[f]
                got[t, m, seed].append(f.result())
                if n % 10 == 0:
                    print(f"{s}: {n}/{len(fut)} mô hình cây, {time.time() - t0:.0f} s", flush=True)
            for (t, m, seed), parts in got.items():
                te = np.concatenate([p[0] for p in parts])
                predictions.update(a.out, m, s, t, seed, ids[te], np.concatenate([p[1] for p in parts]))
            print(f"{s}: đã ghi {a.out} sau {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
