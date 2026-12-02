"""
BƯỚC 4 - Đánh giá (chạy trên laptop, không cần GPU).

Đặt mọi file preds_*.jsonl và meta_*.json vào thư mục results_raw/ rồi chạy:
    python 04_evaluate.py
Kết quả: thư mục results/ (bảng .csv, biểu đồ .png, summary.md)

Script tự nhận diện mô hình theo trường "model" trong file, nên chạy được với 2 hay 7 mô hình.
"""
import glob
import itertools
import json
import os
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.inter_rater import aggregate_raters, fleiss_kappa

LABELS = ["Positive", "Negative", "Neutral"]
N_BOOT = 1000
SEED = 42

# mô hình -> (tên ngắn, khu vực). Mistral là đối chứng, không thuộc khu vực nào.
MODELS = {
    "meta-llama/Llama-3.1-8B-Instruct": ("Llama-3.1-8B", "Mỹ"),
    "google/gemma-2-9b-it": ("Gemma-2-9B", "Mỹ"),
    "Qwen/Qwen2.5-7B-Instruct": ("Qwen2.5-7B", "Trung Quốc"),
    "THUDM/glm-4-9b-chat-hf": ("GLM-4-9B", "Trung Quốc"),
    "Viet-Mistral/Vistral-7B-Chat": ("Vistral-7B", "Việt Nam/ĐNÁ"),
    "vilm/vinallama-7b-chat": ("VinaLLaMA-7B", "Việt Nam/ĐNÁ"),   # thay cho Vistral (không được cấp quyền)
    "SeaLLMs/SeaLLMs-v3-7B-Chat": ("SeaLLMs-v3-7B", "Việt Nam/ĐNÁ"),
    "mistralai/Mistral-7B-Instruct-v0.3": ("Mistral-7B", "Đối chứng"),
}
REGION_COLOR = {"Mỹ": "#2563EB", "Trung Quốc": "#DC2626", "Việt Nam/ĐNÁ": "#059669", "Đối chứng": "#6B7280"}

os.makedirs("results", exist_ok=True)


def macro_f1(y, p):
    return f1_score(y, p, labels=LABELS, average="macro", zero_division=0)


def load():
    gold_rows = [json.loads(l) for l in open("prepared/test_reviews.jsonl", encoding="utf-8")]
    pairs = [(r["review_id"], a, r["gold"][a]) for r in gold_rows for a in r["aspects"]]
    df = pd.DataFrame(pairs, columns=["review_id", "aspect", "gold"])
    n_reviews = len(gold_rows)
    meta = {}
    for path in sorted(glob.glob("results_raw/preds_*.jsonl")):
        rows = [json.loads(l) for l in open(path, encoding="utf-8")]
        model = rows[0]["model"]
        if model not in MODELS:
            print(f"[bỏ qua] {path}: mô hình {model} chưa khai báo trong MODELS")
            continue
        pred = {r["review_id"]: r["pred"] for r in rows}
        if len(pred) < n_reviews:
            print(f"[bỏ qua] {path}: mới có {len(pred)}/{n_reviews} review (bản chạy thử?)")
            continue
        name = MODELS[model][0]
        df[name] = [pred[rid].get(a, "INVALID") for rid, a in zip(df.review_id, df.aspect)]
        mp = path.replace("preds_", "meta_").replace(".jsonl", ".json")
        meta[name] = json.load(open(mp, encoding="utf-8")) if os.path.exists(mp) else {}
    names = [c for c in df.columns if c not in ("review_id", "aspect", "gold")]
    return df, names, meta


ALL = LABELS + ["INVALID"]


def _codes(x):
    return np.searchsorted(np.array(sorted(ALL)), x)


def fast_kappa(y, p):
    """Cohen's Kappa giống sklearn (nhãn = hợp các nhãn xuất hiện), tính bằng ma trận nhầm lẫn để chạy nhanh."""
    k = len(ALL)
    cm = np.bincount(_codes(y) * k + _codes(p), minlength=k * k).reshape(k, k).astype(float)
    n = cm.sum(); po = np.trace(cm) / n; pe = (cm.sum(0) * cm.sum(1)).sum() / n ** 2
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def fast_macro_f1(y, p):
    """Macro-F1 trên 3 nhãn, giống sklearn với labels=LABELS và zero_division=0."""
    out = []
    for l in LABELS:
        tp = np.sum((y == l) & (p == l)); fp = np.sum((y != l) & (p == l)); fn = np.sum((y == l) & (p != l))
        out.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(out))


def bootstrap_ci(df, col, fn):
    """Khoảng tin cậy 95%, lấy mẫu lại theo review (các khía cạnh trong cùng review không độc lập)."""
    rng = np.random.default_rng(SEED)
    groups = [g.index.values for _, g in df.groupby("review_id")]
    gold, pred = df.gold.values, df[col].values
    vals = []
    for _ in range(N_BOOT):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        vals.append(fn(gold[idx], pred[idx]))
    return np.percentile(vals, [2.5, 97.5])


def main():
    df, names, meta = load()
    assert names, "Chưa có file preds đầy đủ nào trong results_raw/"
    region = {MODELS[m][0]: MODELS[m][1] for m in MODELS}
    out = []
    out.append(f"# Kết quả đánh giá ({len(names)} mô hình, {len(df)} cặp khía cạnh-cảm xúc, {df.review_id.nunique()} review)\n")

    # ---------- 1. Từng mô hình so với nhãn người ----------
    rows = []
    for n in names:
        f_lo, f_hi = bootstrap_ci(df, n, fast_macro_f1)
        k_lo, k_hi = bootstrap_ci(df, n, fast_kappa)
        per_class = f1_score(df.gold, df[n], labels=LABELS, average=None, zero_division=0)
        rows.append({"Mô hình": n, "Khu vực": region[n], "Kappa": cohen_kappa_score(df.gold, df[n]),
                     "Kappa CI": f"[{k_lo:.3f}, {k_hi:.3f}]", "Macro-F1": macro_f1(df.gold, df[n]),
                     "Macro-F1 CI": f"[{f_lo:.3f}, {f_hi:.3f}]", "Accuracy": (df.gold == df[n]).mean(),
                     "F1 Pos": per_class[0], "F1 Neg": per_class[1], "F1 Neu": per_class[2],
                     "Sai định dạng (%)": (df[n] == "INVALID").mean() * 100,
                     "Giây/1000 review": meta.get(n, {}).get("seconds_per_1000_reviews", np.nan)})
    t1 = pd.DataFrame(rows).sort_values("Kappa", ascending=False)
    maj = ["Positive"] * len(df)
    t1.round(4).to_csv("results/table1_models_vs_human.csv", index=False, encoding="utf-8-sig")
    out += ["## 1. Từng mô hình so với nhãn người\n", t1.round(3).to_markdown(index=False),
            f"\nMốc đáy (luôn chọn Positive): Macro-F1 = {macro_f1(df.gold, maj):.3f}, Accuracy = {(df.gold == 'Positive').mean():.3f}, Kappa = 0\n"]

    # ---------- 2. Theo khu vực (trung bình các mô hình của khu vực) ----------
    reg = t1[t1["Khu vực"] != "Đối chứng"].groupby("Khu vực")[["Kappa", "Macro-F1", "Accuracy"]].agg(["mean", "count"])
    reg.columns = ["Kappa TB", "Số mô hình", "Macro-F1 TB", "_c1", "Accuracy TB", "_c2"]
    reg = reg[["Số mô hình", "Kappa TB", "Macro-F1 TB", "Accuracy TB"]].sort_values("Kappa TB", ascending=False)
    reg.round(4).to_csv("results/table2_regions.csv", encoding="utf-8-sig")
    out += ["## 2. Theo khu vực (trung bình các mô hình đã có)\n", reg.round(3).to_markdown(), ""]

    # ---------- 3. Từng cặp mô hình: đồng thuận và kiểm định McNemar ----------
    rows = []
    pairs = list(itertools.combinations(names, 2))
    for a, b in pairs:
        ca, cb = (df[a] == df.gold).values, (df[b] == df.gold).values
        n10, n01 = int((ca & ~cb).sum()), int((~ca & cb).sum())
        res = mcnemar([[int((ca & cb).sum()), n10], [n01, int((~ca & ~cb).sum())]], exact=(n10 + n01) < 25, correction=True)
        agree = (df[a] == df[b]).values
        rows.append({"Mô hình A": a, "Mô hình B": b, "Cùng khu vực": region[a] == region[b] and region[a] != "Đối chứng",
                     "Kappa A-B": cohen_kappa_score(df[a], df[b]), "Giống nhau (%)": agree.mean() * 100,
                     "Đúng khi giống nhau (%)": (df.gold[agree] == df[a][agree]).mean() * 100,
                     "Ít nhất 1 bên đúng khi khác nhau (%)": (ca | cb)[~agree].mean() * 100 if (~agree).any() else np.nan,
                     "A đúng, B sai": n10, "A sai, B đúng": n01, "McNemar p": res.pvalue,
                     "Có ý nghĩa (Bonferroni)": res.pvalue < 0.05 / len(pairs)})
    if rows:
        t3 = pd.DataFrame(rows)
        t3.round(4).to_csv("results/table3_pairs.csv", index=False, encoding="utf-8-sig")
        out += ["## 3. Từng cặp mô hình\n", t3.round(3).to_markdown(index=False),
                f"\nNgưỡng Bonferroni: p < {0.05 / len(pairs):.4f} ({len(pairs)} cặp)\n"]

    annot = [n for n in names if region[n] != "Đối chứng"]
    if len(annot) >= 3:
        mat = aggregate_raters(df[annot].replace({l: i for i, l in enumerate(LABELS + ['INVALID'])}).values.astype(int), n_cat=4)[0]
        out.append(f"Fleiss' Kappa giữa {len(annot)} LLM: {fleiss_kappa(mat):.3f}\n")

    # ---------- 4. Theo khía cạnh ----------
    asp = sorted(df.aspect.unique())
    t4 = pd.DataFrame({n: [cohen_kappa_score(g.gold, g[n]) for _, g in df.groupby("aspect")] for n in names}, index=asp)
    t4.insert(0, "Số cặp", df.groupby("aspect").size().values)
    t4.round(4).to_csv("results/table4_kappa_by_aspect.csv", encoding="utf-8-sig")
    out += ["## 4. Kappa với nhãn người theo từng khía cạnh\n", t4.round(3).to_markdown(), ""]

    # ---------- 5. Biểu quyết đa số + giả lập người kiểm tra (cần >= 3 LLM) ----------
    if len(annot) >= 3:
        votes = df[annot].values
        top = [Counter(v).most_common(1)[0] for v in votes]
        maj_label, maj_count = np.array([t[0] for t in top]), np.array([t[1] for t in top])
        rows = [{"Cấu hình": "Biểu quyết đa số (không có người)", "Chuyển cho người (%)": 0.0,
                 "Kappa": cohen_kappa_score(df.gold, maj_label), "Macro-F1": macro_f1(df.gold, maj_label)}]
        for t in range(len(annot), len(annot) // 2, -1):
            final = np.where(maj_count >= t, maj_label, df.gold.values)   # dưới ngưỡng -> người kiểm tra (nhãn gốc)
            rows.append({"Cấu hình": f"Chấp nhận khi >= {t}/{len(annot)} LLM đồng ý", "Chuyển cho người (%)": (maj_count < t).mean() * 100,
                         "Kappa": cohen_kappa_score(df.gold, final), "Macro-F1": macro_f1(df.gold, final)})
        t5 = pd.DataFrame(rows)
        t5.round(4).to_csv("results/table5_vote_hitl.csv", index=False, encoding="utf-8-sig")
        out += ["## 5. Biểu quyết đa số và giả lập người kiểm tra\n", t5.round(3).to_markdown(index=False), ""]

    # ---------- Biểu đồ ----------
    plt.rcParams.update({"font.size": 11})
    fig, ax = plt.subplots(figsize=(7.5, 0.6 * len(t1) + 1.6))
    t = t1.iloc[::-1]
    lo = [float(s.strip("[]").split(",")[0]) for s in t["Kappa CI"]]
    hi = [float(s.strip("[]").split(",")[1]) for s in t["Kappa CI"]]
    ax.barh(t["Mô hình"], t["Kappa"], color=[REGION_COLOR[r] for r in t["Khu vực"]],
            xerr=[t["Kappa"] - lo, np.array(hi) - t["Kappa"]], capsize=3)
    ax.axvline(0.81, ls="--", color="black", lw=1)
    ax.text(0.81, len(t) - 0.4, " người-người 0,81\n (Vi-AbSQA, tham khảo)", fontsize=8, va="top")
    ax.set_xlabel("Cohen's Kappa so với nhãn người (KTC 95%)"); ax.set_xlim(0, 1)
    seen = dict.fromkeys(t1["Khu vực"])
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=REGION_COLOR[r]) for r in seen], list(seen), loc="lower right", fontsize=9)
    fig.tight_layout(); fig.savefig("results/fig1_kappa_by_model.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(1.0 * len(asp) + 2, 0.55 * len(names) + 1.6))
    data = t4[names].T.values
    im = ax.imshow(data, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(asp)), asp, rotation=45, ha="right"); ax.set_yticks(range(len(names)), names)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            ax.text(j, i, f"{data[i, j]:.2f}", ha="center", va="center", fontsize=9)
    fig.colorbar(im, label="Kappa với nhãn người"); fig.tight_layout()
    fig.savefig("results/fig2_kappa_by_aspect.png", dpi=200); plt.close(fig)

    open("results/summary.md", "w", encoding="utf-8").write("\n".join(out))
    print("\n".join(out))
    print("\nĐã ghi kết quả vào thư mục results/")


if __name__ == "__main__":
    main()
