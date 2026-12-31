"""Ghép ba mô hình: hiệu chỉnh theo tần suất lớp rồi lấy trung bình đều."""
import numpy as np

EPS = 1e-9


def adjust(p, prior):
    """q_k = (p_k / π_k) / Σ_j (p_j / π_j): lớp hiếm không bị lớp đông che (logit adjustment, τ = 1)."""
    q = (p + EPS) / prior
    return q / q.sum(1, keepdims=True)


def fuse(probs, priors):
    """probs, priors: cùng thứ tự mô hình → điểm trung bình [N, K]; câu trả lời là lớp có điểm lớn nhất."""
    return np.mean([adjust(p, pi) for p, pi in zip(probs, priors)], axis=0)
