"""Chỉ số đánh giá và khoảng tin cậy bootstrap theo nhóm video."""
import numpy as np


def confusion(y, p, K):
    return np.bincount(y * K + p, minlength=K * K).reshape(K, K).astype(float)


def f1_per_class(C):
    """C [..., K, K] (hàng = nhãn thật) → F1 = 2·TP / (2·TP + FP + FN); lớp không có câu trả lời đúng nhận 0."""
    tp = np.diagonal(C, axis1=-2, axis2=-1)
    den = C.sum(-1) + C.sum(-2)
    return np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), 0.0)


def scores(y, p, K):
    C = confusion(y, p, K)
    f1 = f1_per_class(C)
    return dict(macro_f1=100 * f1.mean(), accuracy=100 * np.trace(C) / C.sum(),
                weighted_f1=100 * (f1 * C.sum(1)).sum() / C.sum(), per_class=100 * f1)


def paired_bootstrap(y, preds_a, preds_b, K, group, n=2000, seed=0):
    """Hiệu macro-F1 trung bình (A − B) và khoảng tin cậy 95%: rút lại cả nhóm video, cùng một mẫu cho hai mô hình."""
    rng = np.random.default_rng(seed)
    _, g = np.unique(group, return_inverse=True)
    G = g.max() + 1

    def by_group(p):
        T = np.zeros((G, K * K))
        np.add.at(T, (g, y * K + p), 1)
        return T
    A, B = [by_group(p) for p in preds_a], [by_group(p) for p in preds_b]
    W = np.stack([np.bincount(rng.integers(0, G, G), minlength=G) for _ in range(n)]).astype(float)
    mf1 = lambda M: f1_per_class((W @ M).reshape(n, K, K)).mean(-1)  # noqa: E731
    d = 100 * (np.mean([mf1(M) for M in A], 0) - np.mean([mf1(M) for M in B], 0))
    point = np.mean([scores(y, p, K)["macro_f1"] for p in preds_a]) - np.mean([scores(y, p, K)["macro_f1"] for p in preds_b])
    return point, np.percentile(d, [2.5, 97.5])
