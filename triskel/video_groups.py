"""Dựng nhóm video từ ảnh và chia 5 fold sao cho clip cùng video luôn nằm một phía.

AIDE không công bố clip nào cắt từ video nào. Hai clip được nối với nhau khi có một trong ba dấu hiệu:
  1. frame cuối của A trùng frame đầu của B ở camera trong xe VÀ camera trước (tương quan ≥ 0,80), và A, B là lựa chọn tốt nhất của nhau;
  2. như trên ở camera trái VÀ camera phải; ngưỡng là mức mà chỉ 1% cặp clip ngẫu nhiên vượt qua (0,742);
  3. cảnh của hai clip gần như giống hệt tại một thời điểm bất kỳ (≥ 0,90; bản VG-2cam-93: ≥ 0,93).
Các clip nối với nhau, trực tiếp hay qua clip trung gian, thành một nhóm video. VG-2cam và VG-2cam-93 chỉ dùng dấu hiệu 1 và 3.
"""
import numpy as np

VIEWS = ("incarframes", "frontframes", "leftframes", "rightframes")
W, H = 64, 36
CUT_THRESHOLD = 0.80
SCENE_THRESHOLD = {"VG-4cam": 0.90, "VG-2cam": 0.90, "VG-2cam-93": 0.93}
FALSE_MATCH = 0.01
FOLD_TOLERANCE, VAL_RANGE = 0.10, (0.13, 0.17)


def read_thumbs(root, ids, log=print):
    """Frame đầu, giữa, cuối của bốn camera, thu nhỏ còn 64 × 36 điểm màu → [clip, camera, 3, 36, 64, 3]."""
    import cv2
    T = np.zeros((len(ids), len(VIEWS), 3, H, W, 3), np.uint8)
    for i, c in enumerate(ids):
        for v, view in enumerate(VIEWS):
            folder = root / f"{c:04d}" / view
            n = max(int(p.stem) for p in folder.glob("*.jpg")) + 1
            for j, k in enumerate((0, 22, 44) if n == 45 else (0, n // 2, n - 1)):
                im = cv2.imread(str(folder / f"{k}.jpg"), cv2.IMREAD_REDUCED_COLOR_4)
                T[i, v, j] = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
        if (i + 1) % 500 == 0:
            log(f"  {i + 1}/{len(ids)} clip")
    return T


def normalize(T):
    """Trừ trung bình, chia độ lớn: tích vô hướng của hai ảnh bằng hệ số tương quan Pearson."""
    x = T.reshape(*T.shape[:-3], -1).astype(np.float32)
    x -= x.mean(-1, keepdims=True)
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-6)


def cut_score(V, views):
    """[A, B] = tương quan (frame cuối A, frame đầu B), lấy giá trị nhỏ nhất của các camera trong `views`."""
    S = None
    for v in views:
        M = V[:, v, 2] @ V[:, v, 0].T
        np.fill_diagonal(M, -1)
        S = M if S is None else np.minimum(S, M)
    return S


def cut_links(S, threshold):
    nxt, prv = S.argmax(1), S.argmax(0)
    return [(a, int(nxt[a])) for a in range(len(S)) if prv[nxt[a]] == a and S[a, nxt[a]] >= threshold]


def scene_score(V):
    """[A, B] = độ giống lớn nhất trên 3 × 3 cặp frame, tính ở camera trong xe và camera trước."""
    n, M = len(V), None
    for v in (0, 1):
        x = V[:, v].reshape(n * 3, -1)
        G = (x @ x.T).reshape(n, 3, n, 3)
        M = G if M is None else np.minimum(M, G)
    S = M.max(axis=(1, 3))
    np.fill_diagonal(S, -1)
    return S


def connected_groups(n, links):
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for a, b in links:
        a, b = find(a), find(b)
        if a != b:
            parent[max(a, b)] = min(a, b)
    return np.unique([find(i) for i in range(n)], return_inverse=True)[1]


def build_groups(T, name):
    """→ (nhóm video của từng clip, ngưỡng camera trái/phải hoặc None)."""
    V = normalize(T)
    # làm tròn float16 như bản đã dùng trong báo cáo, để nhóm video trùng khớp hoàn toàn
    r16 = lambda M: M.astype(np.float16).astype(np.float32)  # noqa: E731
    cut = np.minimum(r16(cut_score(V, [0])), r16(cut_score(V, [1])))
    scene = r16(scene_score(V))
    links = lambda thr: list(zip(*np.where(np.triu(scene >= thr, 1)))) + cut_links(cut, CUT_THRESHOLD)  # noqa: E731
    group = connected_groups(len(T), links(SCENE_THRESHOLD[name]))
    if name != "VG-4cam":
        return group, None
    side = cut_score(V, [2, 3])
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, len(T), 200000), rng.integers(0, len(T), 200000)
    random_pairs = side[a, b][(group[a] != group[b]) & (a != b)]
    threshold = float(np.quantile(random_pairs, 1 - FALSE_MATCH))
    return connected_groups(len(T), links(SCENE_THRESHOLD[name]) + cut_links(side, threshold)), threshold


def label_shift(part, total):
    """Độ lệch tỉ lệ lớp giữa một phần và phần còn lại: 0 = giống hệt, 1 = khác hoàn toàn (total variation)."""
    rest = total - part
    return 0.5 * np.abs(part / max(part.sum(), 1) - rest / max(rest.sum(), 1)).sum()


def _search_folds(size, counts, seed, k=5, steps=60000):
    """Chuyển dần từng nhóm sang fold khác khi độ lệch tỉ lệ lớp giảm; cỡ fold lệch không quá 10%."""
    rng = np.random.default_rng(seed)
    N = size.sum()
    low, high = (1 - FOLD_TOLERANCE) * N / k, (1 + FOLD_TOLERANCE) * N / k
    fold, filled = np.empty(len(size), int), np.zeros(k)
    for g in np.argsort(-size + rng.random(len(size)) * 0.5):
        fold[g] = int(np.argmin(filled))
        filled[fold[g]] += size[g]
    tables = [np.zeros((k, c.shape[1])) for c in counts]
    for t, c in zip(tables, counts):
        np.add.at(t, fold, c)
    totals = [c.sum(0) for c in counts]

    def cost():
        penalty = np.sum(np.maximum(filled - high, 0) + np.maximum(low - filled, 0))
        return sum(np.mean([label_shift(t[f], tot) for f in range(k)]) for t, tot in zip(tables, totals)) + penalty

    def move(g, src, dst):
        for t, c in zip(tables, counts):
            t[src] -= c[g]
            t[dst] += c[g]
        filled[src] -= size[g]
        filled[dst] += size[g]
    cur = cost()
    for _ in range(steps):
        g = rng.integers(len(size))
        src, dst = fold[g], rng.integers(k - 1)
        dst += dst >= src
        move(g, src, dst)
        new = cost()
        if new <= cur:
            fold[g], cur = dst, new
        else:
            move(g, dst, src)
    return fold, cur


def _pick_val(cand, size, counts, seed, steps=20000):
    """Chọn các nhóm video làm phần val, khoảng 15% số clip, tỉ lệ lớp gần phần huấn luyện."""
    rng = np.random.default_rng(seed)
    cand = np.array(cand)
    total = size[cand].sum()
    pick = np.zeros(len(cand), bool)
    for i in rng.permutation(len(cand)):
        if size[cand[pick]].sum() + size[cand[i]] <= 0.15 * total:
            pick[i] = True

    def cost():
        s = size[cand[pick]].sum()
        penalty = max(s - VAL_RANGE[1] * total, 0) + max(VAL_RANGE[0] * total - s, 0)
        return sum(label_shift(c[cand[pick]].sum(0), c[cand].sum(0)) for c in counts) + penalty / 10
    cur = cost()
    for _ in range(steps):
        i = rng.integers(len(cand))
        pick[i] = ~pick[i]
        new = cost()
        if new <= cur:
            cur = new
        else:
            pick[i] = ~pick[i]
    return sorted(int(g) for g in cand[pick])


def assign_folds(group, labels, n_classes, restarts=20, log=print):
    """→ (fold của từng clip, {vòng: các nhóm video làm val}); lấy lần khởi tạo có độ lệch tỉ lệ lớp nhỏ nhất."""
    size = np.bincount(group)
    counts = []
    for y, K in zip(labels, n_classes):
        c = np.zeros((len(size), K))
        np.add.at(c, (group, y), 1)
        counts.append(c)
    best = None
    for seed in range(restarts):
        fold, cur = _search_folds(size, counts, seed)
        if best is None or cur < best[1]:
            best = (fold, cur)
        log(f"  lần khởi tạo {seed + 1}/{restarts}: tổng độ lệch {cur:.4f}")
    fold = best[0]
    val = {str(f): _pick_val(np.where(fold != f)[0], size, counts, seed=100 + f) for f in range(5)}
    return fold[group], val
