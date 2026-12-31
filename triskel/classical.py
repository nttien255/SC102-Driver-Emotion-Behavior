"""Hồi quy logistic (LR), rừng ngẫu nhiên (RF) và mô hình cây tăng cường (HGB) trên đặc trưng tóm tắt."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CAP = 10                                           # một cặp (nhóm video, lớp) dưới 10 clip không được tăng trọng số thêm


def group_class_weights(y, group):
    """w_i = 1 / max(n(nhóm, lớp), 10), chuẩn hoá trung bình 1: video dài không lấn át video ngắn."""
    _, inv, cnt = np.unique(group.astype(np.int64) * 1000 + y, return_inverse=True, return_counts=True)
    w = 1.0 / np.maximum(cnt[inv], CAP)
    return w / w.mean()


def class_priors(y, group, K):
    """→ (tần suất lớp theo trọng số trên, dùng cho HGB và LR của TriSkel; tần suất lớp thô, dùng cho mạng đồ thị)."""
    w = group_class_weights(y, group)
    return np.bincount(y, weights=w, minlength=K) / w.sum(), np.bincount(y, minlength=K) / len(y)


def logistic(class_weight=None):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=1.0, max_iter=3000, class_weight=class_weight))


def boosted_trees(seed=42):
    return HistGradientBoostingClassifier(random_state=seed)


def random_forest(seed=42):
    return make_pipeline(SimpleImputer(strategy="median"),
                         RandomForestClassifier(500, class_weight="balanced_subsample", random_state=seed))
