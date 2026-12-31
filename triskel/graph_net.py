"""UbH-GCN (Wu và cộng sự, ECCV 2024) và bản đa nhiệm UbH-GCN-MT: một thân mạng, mỗi nhiệm vụ một đầu ra.

Các lớp cơ sở lấy từ mã nguồn của tác giả (third_party/UbH-GCN, giấy phép MIT).
"""
import math
import random
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import CLASSES, ROOT
from .features import EDGES14, JOINTS14

sys.path.insert(0, str(ROOT / "third_party/UbH-GCN"))
from graph.tools import get_hierarchical_graph  # noqa: E402
from model.UbHGCN import MultiScale_TemporalConv, UbH_Gconv, bn_init, residual_conv  # noqa: E402

EPOCHS, BATCH, LR, WARMUP = 90, 64, 0.1, 5


def hierarchical_graph():
    """Khớp chia tầng theo số bước tới mũi (khớp 1); mỗi cặp tầng kề nhau được nối đầy đủ, 5 tập cạnh mỗi cặp."""
    n = len(JOINTS14)
    near = {i: set() for i in range(1, n + 1)}
    for a, b in EDGES14:
        near[a].add(b)
        near[b].add(a)
    level, queue = {1: 0}, [1]
    for u in queue:
        for v in sorted(near[u] - level.keys()):
            level[v] = level[u] + 1
            queue.append(v)
    tiers = [[v - 1 for v in range(1, n + 1) if level[v] == k] for k in range(max(level.values()) + 1)]
    pairs = [(tiers[i], tiers[i + 1]) for i in range(len(tiers) - 1)]
    edges = [[[(k, k) for k in up + low], [(j, k) for j in up for k in low], [(j, k) for j in low for k in up]]
             for up, low in pairs]
    return get_hierarchical_graph(n, edges)


class GraphConv(UbH_Gconv):
    """Cùng phép tính với lớp gốc, cộng dồn theo tầng để tiết kiệm bộ nhớ."""

    def forward(self, x):
        total = 0
        for i in range(self.num_layers):
            h = self.conv_down[i](x)
            total = total + torch.cat([self.conv[i][j](torch.einsum("nctu,vu->nctv", h, self.PA[i, j]))
                                       for j in range(self.num_subset)], dim=1)
        c = total.shape[1] // 5
        out = self.bn(total[:, c:] + total[:, :c].repeat(1, self.num_subset - 1, 1, 1))
        return self.relu(out + self.down(x))


class Block(nn.Module):
    """Tích chập đồ thị (giữa các khớp) rồi tích chập theo thời gian, có đường nối tắt."""

    def __init__(self, cin, cout, A, stride=1, residual=True):
        super().__init__()
        self.gcn1 = GraphConv(cin, cout, A, adaptive=True)
        self.tcn1 = MultiScale_TemporalConv(cout, cout, kernel_size=5, stride=stride, dilations=[1, 2], residual=False)
        self.relu = nn.ReLU(inplace=True)
        self.residual = ((lambda x: 0) if not residual else (lambda x: x) if cin == cout and stride == 1
                         else residual_conv(cin, cout, kernel_size=1, stride=stride))

    def forward(self, x):
        return self.relu(self.tcn1(self.gcn1(x)) + self.residual(x))


class UbHGCN(nn.Module):
    def __init__(self, tasks, base=64, dropout=0.25):
        super().__init__()
        A = hierarchical_graph()
        self.data_bn = nn.BatchNorm1d(3 * len(JOINTS14))
        b = base
        cfg = [(3, b, 1, False), (b, b, 1, True), (b, b, 1, True), (b, b, 1, True), (b, 2 * b, 2, True),
               (2 * b, 2 * b, 1, True), (2 * b, 2 * b, 1, True), (2 * b, 4 * b, 2, True), (4 * b, 4 * b, 1, True),
               (4 * b, 4 * b, 1, True)]
        self.layers = nn.ModuleList([Block(i, o, A, s, r) for i, o, s, r in cfg])
        self.heads = nn.ModuleDict({t: nn.Linear(4 * b, len(CLASSES[t])) for t in tasks})
        for t, head in self.heads.items():
            nn.init.normal_(head.weight, 0, math.sqrt(2.0 / len(CLASSES[t])))
        bn_init(self.data_bn, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):                                                # x: [N, 3, 16, 14]
        N, C, T, V = x.shape
        h = self.data_bn(x.permute(0, 3, 1, 2).reshape(N, V * C, T)).reshape(N, V, C, T).permute(0, 2, 3, 1)
        for layer in self.layers:
            h = layer(h)
        h = self.dropout(h.mean(dim=(2, 3)))
        return {t: head(h) for t, head in self.heads.items()}


class BalancedLogitVariation(nn.Module):
    """Hàm mất mát của UbH-GCN: khi học, cộng nhiễu lớn hơn vào điểm của lớp hiếm rồi tính cross-entropy (σ = 4)."""

    def __init__(self, counts, sigma=4.0):
        super().__init__()
        c = torch.tensor(counts, dtype=torch.float32).clamp(min=1)
        rarity = torch.log(c.sum()) - torch.log(c)
        self.register_buffer("w", rarity / rarity.max())
        self.sigma = sigma

    def forward(self, logits, target):
        if self.training:
            logits = logits + (torch.randn_like(logits) * self.sigma).clamp(-1, 1).abs() * self.w
        return F.cross_entropy(logits, target)


def set_seed(seed):
    torch.cuda.manual_seed_all(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False


@torch.no_grad()
def predict_proba(model, X, batch=256):
    model.eval()
    out = [model(X[i:i + batch]) for i in range(0, len(X), batch)]
    return {t: torch.cat([F.softmax(o[t].float(), 1) for o in out]).cpu().numpy() for t in out[0]}


def _record_graph(model, optimizer, step, inputs):
    """Ghi một bước forward + backward thành CUDA graph để chạy nhanh hơn; trạng thái mạng được trả về như cũ."""
    snapshot = {k: v.detach().clone() for k, v in model.state_dict().items()}
    for p in model.parameters():
        p.grad = torch.zeros_like(p)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            step()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        loss = step()
    model.load_state_dict(snapshot)
    return graph, loss


def train(X, Y, train_idx, val_idx, test_idx, seed, epochs=EPOCHS, log=print):
    """Y: {nhiệm vụ: nhãn}. Một nhiệm vụ → UbH-GCN; hai nhiệm vụ → UbH-GCN-MT (hàm mất mát là tổng hai nhiệm vụ).

    → {nhiệm vụ: dict(prob [n_test, K], epoch, val_acc, state)}; epoch chọn theo Accuracy trên phần val, riêng từng nhiệm vụ.
    """
    cuda = torch.cuda.is_available()
    dev = torch.device("cuda" if cuda else "cpu")
    set_seed(seed)
    tasks = list(Y)
    model = UbHGCN(tasks).to(dev)
    losses = {t: BalancedLogitVariation(np.bincount(Y[t][train_idx], minlength=len(CLASSES[t]))).to(dev) for t in tasks}
    opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=0.9, nesterov=True, weight_decay=4e-4)
    Xd, Yd = torch.from_numpy(X).to(dev), {t: torch.from_numpy(Y[t]).to(dev) for t in tasks}
    tr = torch.from_numpy(train_idx).to(dev)
    n_batch = len(train_idx) // BATCH
    order = torch.Generator(device="cpu").manual_seed(seed)
    xb = torch.zeros((BATCH, *Xd.shape[1:]), device=dev)
    yb = {t: torch.zeros(BATCH, dtype=torch.long, device=dev) for t in tasks}

    def step():
        opt.zero_grad(set_to_none=False)
        out = model(xb)
        loss = sum(losses[t](out[t], yb[t]) for t in tasks)
        loss.backward()
        return loss

    model.train()
    graph = None
    if cuda:
        xb.copy_(Xd[tr[:BATCH]])
        for t in tasks:
            yb[t].copy_(Yd[t][tr[:BATCH]])
        graph, _ = _record_graph(model, opt, step, xb)
        set_seed(seed)
    best = {t: dict(val_acc=-1.0) for t in tasks}
    for ep in range(epochs):
        model.train()
        perm = tr[torch.randperm(len(tr), generator=order).to(dev)]
        for b in range(n_batch):
            if ep < WARMUP:
                lr = LR * (ep + 1) / WARMUP
            else:
                done = (n_batch * (ep - WARMUP) + b) / (n_batch * (epochs - WARMUP))
                lr = LR * 1e-3 + 0.5 * (LR - LR * 1e-3) * (1 + math.cos(done * math.pi))
            for g in opt.param_groups:
                g["lr"] = lr
            idx = perm[b * BATCH:(b + 1) * BATCH]
            xb.copy_(Xd[idx])
            for t in tasks:
                yb[t].copy_(Yd[t][idx])
            graph.replay() if graph is not None else step()
            opt.step()
        val = predict_proba(model, Xd[torch.from_numpy(val_idx).to(dev)])
        for t in tasks:
            acc = float((val[t].argmax(1) == Y[t][val_idx]).mean())
            if acc > best[t]["val_acc"]:
                best[t] = dict(val_acc=acc, epoch=ep + 1, state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        if (ep + 1) % 10 == 0:
            log(f"  epoch {ep + 1:2d}  " + "  ".join(f"val Acc {t} {100 * best[t]['val_acc']:.1f} (tốt nhất)" for t in tasks))
    Xte = Xd[torch.from_numpy(test_idx).to(dev)]
    for t in tasks:
        model.load_state_dict(best[t]["state"])
        best[t]["prob"] = predict_proba(model, Xte)[t]
    return best
