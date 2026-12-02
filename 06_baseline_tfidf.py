"""
BƯỚC 5 - Mốc tham chiếu: TF-IDF + SVM và TF-IDF + LightGBM, học từ nhãn người (chạy trên laptop, không cần GPU).

- Huấn luyện trên toàn bộ tập Train (nhãn người), chọn cấu hình trên tập Dev (Macro-F1), đánh giá trên tập Test.
- Bài toán ACSC: mỗi khía cạnh một bộ phân loại riêng, dùng chung bộ TF-IDF (từ đơn và cặp từ).
- LightGBM chạy 3 seed, báo cáo trung bình ± độ lệch chuẩn. SVM là tất định nên chạy 1 lần.

Chạy: python 06_baseline_tfidf.py
Đầu ra: results_baseline/preds_*.jsonl (cùng định dạng Bước 2), results/table6_baselines.csv, results/summary_baseline.md
"""
import itertools
import json
import os
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import cohen_kappa_score, f1_score
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore")
LABELS = ["Positive", "Negative", "Neutral"]
SEEDS = [42, 43, 44]
N_BOOT = 1000
os.makedirs("results_baseline", exist_ok=True)
os.makedirs("results", exist_ok=True)

SVM_GRID = [{"C": c, "class_weight": w} for c in [0.1, 0.3, 1.0, 3.0] for w in [None, "balanced"]]
LGB_GRID = [{"n_estimators": n, "num_leaves": l, "class_weight": w}
            for n in [200, 500] for l in [15, 31] for w in [None, "balanced"]]


def macro_f1(y, p):
    return f1_score(y, p, labels=LABELS, average="macro", zero_division=0)


def fit_predict(kind, params, seed, Xtr, ytr, atr, Xev, aev):
    """Một bộ phân loại cho mỗi khía cạnh. Khía cạnh chỉ có một nhãn trong Train thì dự đoán nhãn đó."""
    pred = np.empty(Xev.shape[0], dtype=object)
    for a in np.unique(aev):
        tr, ev = atr == a, aev == a
        classes = np.unique(ytr[tr])
        if len(classes) == 1:
            pred[ev] = classes[0]
            continue
        if kind == "svm":
            clf = LinearSVC(C=params["C"], class_weight=params["class_weight"], random_state=seed, max_iter=5000)
        else:
            clf = lgb.LGBMClassifier(n_estimators=params["n_estimators"], num_leaves=params["num_leaves"],
                                     class_weight=params["class_weight"], learning_rate=0.05,
                                     random_state=seed, n_jobs=-1, verbose=-1)
        clf.fit(Xtr[tr], ytr[tr])
        pred[ev] = clf.predict(Xev[ev])
    return pred


def fast_kappa(y, p):
    cats = np.array(sorted(set(LABELS)))
    k = len(cats)
    cm = np.bincount(np.searchsorted(cats, y) * k + np.searchsorted(cats, p), minlength=k * k).reshape(k, k).astype(float)
    n = cm.sum(); po = np.trace(cm) / n; pe = (cm.sum(0) * cm.sum(1)).sum() / n ** 2
    return (po - pe) / (1 - pe)


def boot_ci(y, p, groups):
    rng = np.random.default_rng(42)
    vals = [fast_kappa(y[i], p[i]) for i in (np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))]) for _ in range(N_BOOT))]
    return np.percentile(vals, [2.5, 97.5])


def main():
    tr = pd.read_csv("data/Train_aspect_sentiment.csv")
    dv = pd.read_csv("data/Dev_aspect_sentiment.csv")
    test_rows = [json.loads(l) for l in open("prepared/test_reviews.jsonl", encoding="utf-8")]
    te = pd.DataFrame([(r["review_id"], r["comment"], a, r["gold"][a]) for r in test_rows for a in r["aspects"]],
                      columns=["review_id", "comment", "aspect", "sentiment"])

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=True)
    Xtr = vec.fit_transform(tr.comment.astype(str))                    # chỉ học từ vựng trên Train
    Xdv, Xte = vec.transform(dv.comment.astype(str)), vec.transform(te.comment.astype(str))
    ytr, ydv, yte = tr.sentiment.values, dv.sentiment.values, te.sentiment.values
    atr, adv, ate = tr.aspect.values, dv.aspect.values, te.aspect.values

    groups = [g.index.values for _, g in te.groupby("review_id")]
    rows, out = [], ["# Mốc tham chiếu TF-IDF (học từ nhãn người)\n",
                     f"Train {len(tr)} cặp, Dev {len(dv)} cặp, Test {len(te)} cặp. Từ vựng TF-IDF: {len(vec.vocabulary_)} đặc trưng.\n"]

    for kind, grid, name in [("svm", SVM_GRID, "TF-IDF + SVM"), ("lgb", LGB_GRID, "TF-IDF + LightGBM")]:
        seeds = [SEEDS[0]] if kind == "svm" else SEEDS
        # chọn cấu hình trên Dev (seed đầu tiên), không nhìn tập Test
        scores = [(macro_f1(ydv, fit_predict(kind, p, seeds[0], Xtr, ytr, atr, Xdv, adv)), i) for i, p in enumerate(grid)]
        best_dev, best_i = max(scores)
        params = grid[best_i]
        out.append(f"**{name}**: cấu hình chọn trên Dev = {params} (Macro-F1 Dev = {best_dev:.3f})\n")
        ks, fs, accs, per = [], [], [], []
        for s in seeds:
            p = fit_predict(kind, params, s, Xtr, ytr, atr, Xte, ate)
            ks.append(cohen_kappa_score(yte, p)); fs.append(macro_f1(yte, p)); accs.append((p == yte).mean())
            per.append(f1_score(yte, p, labels=LABELS, average=None, zero_division=0))
            with open(f"results_baseline/preds_{kind}_seed{s}.jsonl", "w", encoding="utf-8") as f:
                for rid, g in te.assign(pred=p).groupby("review_id", sort=False):
                    f.write(json.dumps({"review_id": int(rid), "model": f"baseline/tfidf-{kind}",
                                        "pred": dict(zip(g.aspect, g.pred))}, ensure_ascii=False) + "\n")
            if s == seeds[0]:
                lo, hi = boot_ci(yte, p, groups)
                asp = {a: cohen_kappa_score(yte[ate == a], p[ate == a]) for a in sorted(np.unique(ate))}
        per = np.mean(per, axis=0)
        rows.append({"Mô hình": name, "Số seed": len(seeds),
                     "Kappa": np.mean(ks), "Kappa SD": np.std(ks), "Kappa CI (seed đầu)": f"[{lo:.3f}, {hi:.3f}]",
                     "Macro-F1": np.mean(fs), "Macro-F1 SD": np.std(fs), "Accuracy": np.mean(accs),
                     "F1 Pos": per[0], "F1 Neg": per[1], "F1 Neu": per[2],
                     **{f"Kappa {a}": v for a, v in asp.items()}})

    t = pd.DataFrame(rows)
    t.round(4).to_csv("results/table6_baselines.csv", index=False, encoding="utf-8-sig")
    main_cols = ["Mô hình", "Số seed", "Kappa", "Kappa SD", "Kappa CI (seed đầu)", "Macro-F1", "Macro-F1 SD", "Accuracy", "F1 Pos", "F1 Neg", "F1 Neu"]
    out += ["## Kết quả trên tập Test\n", t[main_cols].round(3).to_markdown(index=False), "",
            "## Kappa theo khía cạnh\n", t.set_index("Mô hình")[[c for c in t.columns if c.startswith("Kappa ") and c not in ("Kappa SD", "Kappa CI (seed đầu)")]].round(3).T.to_markdown(), ""]
    open("results/summary_baseline.md", "w", encoding="utf-8").write("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
