"""Bước 5. Ghép TriSkel và tính các bảng kết quả của báo cáo từ predictions/ (không cần dữ liệu AIDE, không cần GPU, dưới 1 phút).

    python scripts/5_evaluate.py                 bốn cách chia → results/summary.md, results/summary.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from triskel import classical, config as C, data, predictions  # noqa: E402
from triskel.evaluate import paired_bootstrap, scores  # noqa: E402
from triskel.fusion import adjust, fuse  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
BASELINES = ("LR", "RF", "HGB", "UbH-GCN", "UbH-GCN-MT")
FUSED = ("TriSkel", "TriSkel, bỏ hiệu chỉnh", "TriSkel, bỏ UbH-GCN-MT", "HGB 244 + hiệu chỉnh", "UbH-GCN-MT + hiệu chỉnh",
         "HGB 196 + hiệu chỉnh", "UbH-GCN + hiệu chỉnh", "3×UbH-GCN + hiệu chỉnh")
VIDEO_SPLITS = C.SPLIT_NAMES[1:]
# các dòng của từng bảng: (tên trong báo cáo, tên mô hình ở đây)
TABLE7 = [("Lớp đông nhất",) * 2, ("LR (196 chiều)", "LR"), ("RF (196 chiều)", "RF"), ("HGB (196 chiều)", "HGB"),
          ("UbH-GCN (đơn nhiệm)", "UbH-GCN"), ("HGB + hiệu chỉnh", "HGB 196 + hiệu chỉnh"), ("UbH-GCN-MT (đa nhiệm)", "UbH-GCN-MT"),
          ("TriSkel bỏ GCN (CPU)", "TriSkel, bỏ UbH-GCN-MT"), ("TriSkel (đầy đủ)", "TriSkel")]
TABLE8 = [("TriSkel", "HGB"), ("TriSkel", "UbH-GCN"), ("TriSkel", "UbH-GCN + hiệu chỉnh"), ("TriSkel", "3×UbH-GCN + hiệu chỉnh"),
          ("TriSkel", "HGB 196 + hiệu chỉnh"), ("TriSkel", "TriSkel, bỏ UbH-GCN-MT"), ("UbH-GCN", "HGB"), ("UbH-GCN-MT", "UbH-GCN")]
TABLE10 = [("HGB", "HGB"), ("HGB + hiệu chỉnh", "HGB 196 + hiệu chỉnh"), ("UbH-GCN", "UbH-GCN"), ("TriSkel", "TriSkel")]
TABLE11 = [("HGB, 196 đặc trưng", "HGB"), ("HGB, 196 đặc trưng, hiệu chỉnh", "HGB 196 + hiệu chỉnh"),
           ("HGB, 244 đặc trưng, trọng số, hiệu chỉnh", "HGB 244 + hiệu chỉnh"), ("UbH-GCN-MT", "UbH-GCN-MT"),
           ("UbH-GCN-MT, hiệu chỉnh", "UbH-GCN-MT + hiệu chỉnh"), ("TriSkel bỏ hiệu chỉnh", "TriSkel, bỏ hiệu chỉnh"),
           ("TriSkel bỏ mạng đồ thị (chỉ CPU)", "TriSkel, bỏ UbH-GCN-MT"), ("TriSkel (đầy đủ)", "TriSkel")]
TASK_NAME = {"emotion": "Cảm xúc", "behavior": "Hành vi"}
ids, Y, official = data.load_labels()


def answers(split, task):
    """→ (câu trả lời của mọi mô hình: danh sách theo lần chạy, chỉ số clip kiểm tra, nhóm video)."""
    y, K = Y[task], len(C.CLASSES[task])
    rounds, group = data.load_split(split, ids, official)
    test = np.sort(np.concatenate([te for _, _, te in rounds]))
    prob = {m: predictions.load(m, split, ids, task) for m in (*BASELINES, "TriSkel-HGB", "TriSkel-LR")}
    pred = {m: [p[test].argmax(1) for _, p in sorted(prob[m].items())] for m in BASELINES}
    majority = np.zeros(len(ids), int)
    fused = {m: {s: np.zeros((len(ids), K)) for s in C.SEEDS} for m in FUSED}
    gcn_mean = np.mean([prob["UbH-GCN"][s] for s in C.SEEDS], 0)
    for tr, va, te in rounds:
        fit = np.concatenate([tr, va])                                     # HGB 196 đặc trưng học trên huấn luyện + val
        majority[te] = np.bincount(y[fit], minlength=K).argmax()
        pi_w, pi = classical.class_priors(y[tr], group[tr], K)
        hgb, lr = prob["TriSkel-HGB"][1][te], prob["TriSkel-LR"][1][te]
        for s in C.SEEDS:
            gcn = prob["UbH-GCN-MT"][s][te]
            out = (fuse([hgb, lr, gcn], [pi_w, pi_w, pi]), np.mean([hgb, lr, gcn], axis=0), fuse([hgb, lr], [pi_w, pi_w]),
                   adjust(hgb, pi_w), adjust(gcn, pi), adjust(prob["HGB"][1][te], np.bincount(y[fit], minlength=K) / len(fit)),
                   adjust(prob["UbH-GCN"][s][te], pi), adjust(gcn_mean[te], pi))
            for m, q in zip(FUSED, out):
                fused[m][s][te] = q
    pred["Lớp đông nhất"] = [majority[test]]
    pred.update({m: [v[s][test].argmax(1) for s in C.SEEDS] for m, v in fused.items()})
    if split == "Official":                                                # UbH-GCN trên Official chỉ lưu câu trả lời, không hiệu chỉnh được
        pred = {m: v for m, v in pred.items() if m not in ("UbH-GCN + hiệu chỉnh", "3×UbH-GCN + hiệu chỉnh")}
    return pred, test, group[test]


def evaluate(split, task):
    """→ điểm của mọi mô hình và chênh lệch kèm khoảng tin cậy của các phép so ở Bảng 8."""
    K = len(C.CLASSES[task])
    pred, test, group = answers(split, task)
    y = Y[task][test]
    models, comparisons = {}, {}
    for m, runs in pred.items():
        s = [scores(y, p, K) for p in runs]
        models[m] = dict({k: float(np.mean([x[k] for x in s])) for k in ("macro_f1", "accuracy", "weighted_f1")},
                         per_class=np.mean([x["per_class"] for x in s], 0).round(4).tolist(), runs=[float(x["macro_f1"]) for x in s])
    for a, b in TABLE8:
        if b in pred:
            pa, pb = pred[a], pred[b]
            n = max(len(pa), len(pb))
            d, ci = paired_bootstrap(y, pa * (n // len(pa)), pb * (n // len(pb)), K, group)
            comparisons[f"{a} − {b}"] = dict(delta=float(d), ci=[float(v) for v in ci])
    return dict(n_test=len(test), models=models, comparisons=comparisons)


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "| --- |" + " ---: |" * (len(head) - 1), *("| " + " | ".join(r) + " |" for r in rows), ""]


def report_tables(res):
    """Các bảng của báo cáo, cùng thứ tự dòng, làm tròn một chữ số."""
    num = lambda v, sign="": f"{v:{sign}.1f}".replace(".", ",").replace("-", "−")  # noqa: E731
    f1 = lambda sp, t, m: num(res[sp][t]["models"][m]["macro_f1"])  # noqa: E731
    acc = lambda t, m: num(res["VG-4cam"][t]["models"][m]["accuracy"])  # noqa: E731
    pairs = lambda splits: [f"{sp} {n}" for sp in splits for n in ("CX", "HV")]  # noqa: E731
    L = ["## Bảng 7. macro-F1 trên bốn cách chia, Accuracy trên VG-4cam", "", "CX: cảm xúc; HV: hành vi.", "",
         *table(["Mô hình", *pairs(C.SPLIT_NAMES), "VG-4cam Acc CX", "VG-4cam Acc HV"],
                [[n, *(f1(sp, t, m) for sp in C.SPLIT_NAMES for t in C.TASKS), *(acc(t, m) for t in C.TASKS)] for n, m in TABLE7]),
         "## Bảng 8. Chênh lệch macro-F1 [khoảng tin cậy 95%]", "", "HGB 196 + hiệu chỉnh là mốc \"HGB + hiệu chỉnh\" của báo cáo.", ""]
    for t in reversed(C.TASKS):
        cell = lambda c: f"{num(c['delta'], '+')} [{num(c['ci'][0], '+')}; {num(c['ci'][1], '+')}]"  # noqa: E731
        L += table([TASK_NAME[t], *VIDEO_SPLITS],
                   [[f"{a} − {f'({b})' if '+' in b or ',' in b else b}", *(cell(res[sp][t]["comparisons"][f"{a} − {b}"]) for sp in VIDEO_SPLITS)]
                    for a, b in TABLE8])
    L += ["## Bảng 10. F1 từng lớp trên VG-4cam", ""]
    for t in C.TASKS:
        L += table([TASK_NAME[t], *(n for n, _ in TABLE10)],
                   [[c, *(num(res["VG-4cam"][t]["models"][m]["per_class"][i]) for _, m in TABLE10)] for i, c in enumerate(C.CLASSES[t])])
    return L + ["## Bảng 11. Phân tích thành phần (macro-F1)", "",
                *table(["Cấu hình", *pairs(VIDEO_SPLITS)], [[n, *(f1(sp, t, m) for sp in VIDEO_SPLITS for t in C.TASKS)] for n, m in TABLE11])]


def details(split, task, r):
    rows = [[m, *(f"{s[k]:.2f}" for k in ("macro_f1", "accuracy", "weighted_f1")), *(f"{v:.1f}" for v in s["per_class"])] for m, s in r["models"].items()]
    return [f"### {split} – {TASK_NAME[task].lower()} ({r['n_test']} clip kiểm tra)", "",
            *table(["Mô hình", "macro-F1", "Accuracy", "weighted-F1", *C.CLASSES[task]], rows)]


def main():
    res = {}
    for split in C.SPLIT_NAMES:
        res[split] = {t: evaluate(split, t) for t in C.TASKS}
        e, b = (res[split][t]["models"]["TriSkel"]["macro_f1"] for t in C.TASKS)
        print(f"{split}: TriSkel cảm xúc {e:.2f}, hành vi {b:.2f}", flush=True)
    L = ["# Kết quả – tự sinh bởi scripts/5_evaluate.py", "",
         "Điểm là trung bình ba lần chạy, tính trên mọi clip kiểm tra gộp lại. Khoảng tin cậy 95%: bootstrap theo nhóm video.", "",
         *report_tables(res), "## Chi tiết mọi mô hình trên từng cách chia", ""]
    L += [line for sp in C.SPLIT_NAMES for t in C.TASKS for line in details(sp, t, res[sp][t])]
    C.RESULTS.mkdir(exist_ok=True)
    (C.RESULTS / "summary.md").write_text("\n".join(L), encoding="utf-8")
    (C.RESULTS / "summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Đã ghi results/summary.md và results/summary.json")


if __name__ == "__main__":
    main()
