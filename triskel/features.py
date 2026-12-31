"""Biểu diễn khung xương: 244 đặc trưng tóm tắt một clip, và chuỗi 16 thời điểm × 14 khớp cho mạng đồ thị."""
import numpy as np

IMG_W, IMG_H = 1920.0, 1080.0
NECK, L_SHOULDER, R_SHOULDER = 18, 5, 6
BODY = list(range(0, 13)) + [17, 18]               # 15 điểm thân; cộng tâm hai bàn tay và tâm mặt = 18 điểm
HEAD = [0, 1, 2, 3, 4, 17]                         # mũi, hai mắt, hai tai, đỉnh đầu
L_HAND = [9] + list(range(94, 115))                # cổ tay + 21 điểm bàn tay
R_HAND = [10] + list(range(115, 136))
NEAR, VISIBLE = 0.5, 0.3                           # tay "gần" đầu: < 0,5 độ rộng vai; tay "nhìn thấy": độ tin cậy > 0,3

JOINTS14 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 17, 18, 19]
EDGES14 = [(1, 13), (2, 1), (3, 1), (4, 2), (5, 3), (6, 13), (7, 13), (8, 6), (9, 7), (10, 8), (11, 9), (12, 1),
           (13, 14)]                               # cạnh giải phẫu, đánh số từ 1 (như UbH-GCN)
N_FRAMES = 16


def shoulder_width(xy):
    w = np.nanmedian(np.linalg.norm(xy[:, L_SHOULDER] - xy[:, R_SHOULDER], axis=1))
    return w if w and np.isfinite(w) and w > 1 else 100.0


def basic_features(kp, n_people):
    """196 đặc trưng: vị trí 18 điểm so với cổ (TB, độ lệch chuẩn, nhỏ nhất, lớn nhất, mức cử động) và 16 số phụ."""
    seen = ~np.isnan(kp[:, 0, 0])
    k = kp[seen]
    xy, conf = k[:, :, :2], k[:, :, 2]
    neck, sw = xy[:, NECK], shoulder_width(xy)
    points = np.concatenate([xy[:, BODY], xy[:, 94:115].mean(1, keepdims=True), xy[:, 115:136].mean(1, keepdims=True),
                             xy[:, 26:94].mean(1, keepdims=True)], axis=1)
    rel = ((points - neck[:, None, :]) / sw).reshape(len(k), -1)                       # [T, 36]
    motion = np.abs(np.diff(rel, axis=0)).mean(0) if len(rel) > 1 else np.zeros(rel.shape[1])
    face = xy[:, 26:94]
    face_c = face.mean(1)
    seat = []                                                                         # chỗ ngồi: vị trí cổ và mặt trong ảnh
    for c in (neck, face_c):
        seat += [c[:, 0].mean() / IMG_W, c[:, 1].mean() / IMG_H, c[:, 0].std() / IMG_W, c[:, 1].std() / IMG_H]
    quality = [np.nanmedian(face[..., 0].max(1) - face[..., 0].min(1)) / sw, conf[:, :26].mean(), conf[:, 26:94].mean(),
               conf[:, 94:115].mean(), conf[:, 115:136].mean(), np.nanmean(n_people), seen.mean(), sw / IMG_W]
    return np.concatenate([rel.mean(0), rel.std(0), rel.min(0), rel.max(0), motion, seat, quality]).astype(np.float32)


def _center(xy, conf, idx):
    """Tâm của các điểm idx theo từng frame, trọng số là độ tin cậy."""
    w = conf[:, idx]
    tot = w.sum(1, keepdims=True)
    c = (w[..., None] * xy[:, idx]).sum(1) / np.where(tot > 1e-6, tot, 1.0)
    return np.where(tot > 1e-6, c, xy[:, idx].mean(1))


def _slope(a):
    ok = np.isfinite(a)
    return float(np.polyfit(np.linspace(0.0, 1.0, len(a))[ok], a[ok], 1)[0]) if ok.sum() > 1 else np.nan


def hand_head_features(kp):
    """48 đặc trưng tay–đầu: khoảng cách tay tới đầu, tay có nhìn thấy, độ cúi và góc đầu, tốc độ đầu, cổ, hai tay."""
    k = kp[~np.isnan(kp[:, 0, 0])]
    xy, conf = k[:, :, :2].astype(np.float64), k[:, :, 2].astype(np.float64)
    sw = shoulder_width(xy)
    head, left, right, neck = _center(xy, conf, HEAD), _center(xy, conf, L_HAND), _center(xy, conf, R_HAND), xy[:, NECK]
    d_left, d_right, d_hands = (np.linalg.norm(a - b, axis=1) / sw for a, b in ((left, head), (right, head), (left, right)))
    f = []
    for d in (d_left, d_right, d_hands):
        f += [d.min(), d.mean(), d.std(), (d < NEAR).mean()]
    f += [(np.maximum(conf[:, 9], conf[:, 94:115].mean(1)) > VISIBLE).mean(),
          (np.maximum(conf[:, 10], conf[:, 115:136].mean(1)) > VISIBLE).mean(),
          (left[:, 1] < neck[:, 1]).mean(), (right[:, 1] < neck[:, 1]).mean()]
    drop, forward = (head[:, 1] - neck[:, 1]) / sw, (head[:, 0] - neck[:, 0]) / sw
    angle = np.arctan2(head[:, 0] - neck[:, 0], neck[:, 1] - head[:, 1])
    for a in (drop, forward, angle):
        f += [a.mean(), a.std(), a.min(), a.max(), np.abs(np.diff(a)).mean() if len(a) > 1 else np.nan]
    f += [_slope(drop), _slope(forward), _slope(np.minimum(d_left, d_right))]
    tilt = (xy[:, R_SHOULDER, 1] - xy[:, L_SHOULDER, 1]) / sw
    f += [tilt.mean(), tilt.std()]
    for p in (head, neck, left, right):
        v = np.linalg.norm(np.diff(p, axis=0), axis=1) / sw if len(p) > 1 else np.array([np.nan])
        f += [v.mean(), v.std(), np.percentile(v, 90)]
    return np.array(f, np.float32)


def skeleton16(kp):
    """[3, 16, 14]: x, y, độ tin cậy của 14 khớp tại 16 thời điểm cách đều trong 45 frame đầu; không thấy người → 0."""
    k = kp[:45]
    t = np.linspace(0, len(k) - 1, N_FRAMES).astype(int)
    return np.nan_to_num(k[t], nan=0.0).transpose(2, 0, 1)[..., JOINTS14].astype(np.float32)
