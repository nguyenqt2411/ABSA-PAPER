"""
BƯỚC 4b - Đánh giá kiểm tra chéo trong khu vực, biểu quyết liên khu vực và giả lập người kiểm tra.

Đầu vào : prepared/test_reviews.jsonl, results_raw/preds_*.jsonl (Bước 2), results_xcheck/xcheck_*.jsonl (Bước 3)
Đầu ra  : results/xcheck_*.csv, results/fig3_human_tradeoff.png, results/summary_xcheck.md

Quy tắc (giống bản báo cáo định hướng):
  C2 - Khu vực: hai mô hình giống nhau -> chấp nhận; khác nhau -> mỗi mô hình xem nhãn của bên kia và trả lời lại;
       hai nhãn mới giống nhau -> chấp nhận; vẫn khác -> chuyển cho người.
  C3 - Liên khu vực: biểu quyết đa số trên nhãn đã chấp nhận của các khu vực (cần ít nhất 2 khu vực cùng nhãn).
  C4 - Con người: các cặp chưa được chấp nhận được thay bằng nhãn gốc (giả lập người kiểm tra).
Mốc so sánh cho C2: khi hai mô hình bất đồng thì chọn ngẫu nhiên một trong hai nhãn (không kiểm tra chéo).
"""
import json
import os
import itertools

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score
from statsmodels.stats.contingency_tables import mcnemar

LABELS = ["Positive", "Negative", "Neutral"]
SEED = 42
N_BOOT = 1000
REGIONS = {
    "Mỹ": ("meta-llama/Llama-3.1-8B-Instruct", "google/gemma-2-9b-it"),
    "Trung Quốc": ("Qwen/Qwen2.5-7B-Instruct", "THUDM/glm-4-9b-chat-hf"),
    "Việt Nam/ĐNÁ": ("vilm/vinallama-7b-chat", "SeaLLMs/SeaLLMs-v3-7B-Chat"),
}
short = lambda m: m.split("/")[-1]
os.makedirs("results", exist_ok=True)


def kappa(y, p):
    return cohen_kappa_score(y, p)


def fast_kappa(y, p):
    cats = np.array(sorted(set(LABELS) | {"INVALID", ""}))
    k = len(cats)
    cm = np.bincount(np.searchsorted(cats, y) * k + np.searchsorted(cats, p), minlength=k * k).reshape(k, k).astype(float)
    n = cm.sum(); po = np.trace(cm) / n; pe = (cm.sum(0) * cm.sum(1)).sum() / n ** 2
    return (po - pe) / (1 - pe)


def macro_f1(y, p):
    return f1_score(y, p, labels=LABELS, average="macro", zero_division=0)


def boot_ci(gold, pred, groups, fn):
    rng = np.random.default_rng(SEED)
    vals = []
    for _ in range(N_BOOT):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        vals.append(fn(gold[idx], pred[idx]))
    return np.percentile(vals, [2.5, 97.5])


def main():
    rows = [json.loads(l) for l in open("prepared/test_reviews.jsonl", encoding="utf-8")]
    pairs = [(r["review_id"], a) for r in rows for a in r["aspects"]]
    rows_by = {r["review_id"]: r for r in rows}
    gold = np.array([rows_by[rid]["gold"][a] for rid, a in pairs])
    review_of = np.array([rid for rid, _ in pairs])
    groups = [np.where(review_of == rid)[0] for rid in rows_by]

    def preds(model):
        d = {json.loads(l)["review_id"]: json.loads(l)["pred"] for l in open(f"results_raw/preds_{short(model)}.jsonl", encoding="utf-8")}
        return np.array([d[rid].get(a, "INVALID") for rid, a in pairs])

    def xcheck(model, partner):
        d = {}
        for l in open(f"results_xcheck/xcheck_{short(model)}__vs__{short(partner)}.jsonl", encoding="utf-8"):
            r = json.loads(l)
            for a, v in r["final"].items():
                d[(r["review_id"], a)] = v
        return d

    rng = np.random.default_rng(SEED)
    out = ["# Kết quả kiểm tra chéo, biểu quyết và giả lập người kiểm tra\n",
           f"{len(pairs)} cặp khía cạnh-cảm xúc, {len(rows)} review. Nhãn chuẩn: nhãn người của UIT-ViSFD.\n"]

    behav, region_rows, accepted, full_label, full_rand = [], [], {}, {}, {}
    for reg, (m1, m2) in REGIONS.items():
        p1, p2 = preds(m1), preds(m2)
        x1, x2 = xcheck(m1, m2), xcheck(m2, m1)
        agree = (p1 == p2) & np.isin(p1, LABELS)
        dis = p1 != p2
        f1_ = np.array([x1.get(k, "") for k in pairs])
        f2_ = np.array([x2.get(k, "") for k in pairs])
        assert ((f1_ != "") == dis).all() and ((f2_ != "") == dis).all(), f"{reg}: file kiểm tra chéo không khớp tập bất đồng"

        # hành vi khi được hỏi lại
        for m, own, other, fin in [(m1, p1, p2, f1_), (m2, p2, p1, f2_)]:
            o, t, f, g = own[dis], other[dis], fin[dis], gold[dis]
            behav.append({"Khu vực": reg, "Mô hình được hỏi lại": short(m), "Số cặp": int(dis.sum()),
                          "Giữ nhãn cũ (%)": (f == o).mean() * 100, "Đổi theo bên kia (%)": (f == t).mean() * 100,
                          "Nhãn khác / sai định dạng (%)": (~np.isin(f, [o, t]) | ~np.isin(f, LABELS)).mean() * 100 if len(f) else 0,
                          "Đúng trước (%)": (o == g).mean() * 100, "Đúng sau (%)": (f == g).mean() * 100,
                          "Sửa sai thành đúng": int(((o != g) & (f == g)).sum()),
                          "Sửa đúng thành sai": int(((o == g) & (f != g)).sum())})

        resolved = dis & (f1_ == f2_) & np.isin(f1_, LABELS)
        acc_mask = agree | resolved
        lab = np.where(agree, p1, np.where(resolved, f1_, ""))
        accepted[reg] = lab                                          # "" = chưa được chấp nhận
        # nhãn đầy đủ không có người: phần còn lại chọn ngẫu nhiên giữa hai nhãn sau kiểm tra chéo
        pick = rng.integers(0, 2, len(pairs))
        full_label[reg] = np.where(acc_mask, lab, np.where(pick == 0, f1_, f2_))
        full_label[reg] = np.where(full_label[reg] == "", p1, full_label[reg])   # cặp hai bên cùng INVALID
        # mốc: không kiểm tra chéo, bất đồng thì chọn ngẫu nhiên một trong hai nhãn Bước 2
        full_rand[reg] = np.where(dis, np.where(pick == 0, p1, p2), p1)
        with_human = np.where(acc_mask, lab, gold)

        region_rows.append({
            "Khu vực": reg, "Bất đồng ở Bước 2 (%)": dis.mean() * 100,
            "Kappa hai mô hình": kappa(p1, p2),
            "Đúng khi đồng ý ngay (%)": (p1[agree] == gold[agree]).mean() * 100,
            "Giải quyết được bằng kiểm tra chéo (% cặp bất đồng)": resolved[dis].mean() * 100,
            "Đúng khi giải quyết được (%)": (f1_[resolved] == gold[resolved]).mean() * 100 if resolved.any() else np.nan,
            "Chấp nhận tự động (%)": acc_mask.mean() * 100,
            "Kappa mốc ngẫu nhiên (không kiểm tra chéo)": kappa(gold, full_rand[reg]),
            "Kappa sau kiểm tra chéo (không người)": kappa(gold, full_label[reg]),
            "Macro-F1 sau kiểm tra chéo (không người)": macro_f1(gold, full_label[reg]),
            "Chuyển cho người (%)": (~acc_mask).mean() * 100,
            "Kappa sau kiểm tra chéo + người": kappa(gold, with_human),
        })

    tb = pd.DataFrame(behav)
    tr = pd.DataFrame(region_rows)
    tb.round(3).to_csv("results/xcheck_behaviour.csv", index=False, encoding="utf-8-sig")
    tr.round(4).to_csv("results/xcheck_regions.csv", index=False, encoding="utf-8-sig")
    out += ["## A. Hành vi khi được hỏi lại\n", tb.round(1).to_markdown(index=False), "",
            "## B. Nhãn khu vực (C2)\n", tr.set_index("Khu vực").round(3).T.to_markdown(), ""]

    # KTC và McNemar giữa các khu vực (nhãn sau kiểm tra chéo, không người)
    ci_rows = []
    for reg in REGIONS:
        lo, hi = boot_ci(gold, full_label[reg], groups, fast_kappa)
        lo0, hi0 = boot_ci(gold, full_rand[reg], groups, fast_kappa)
        ci_rows.append({"Khu vực": reg, "Kappa sau kiểm tra chéo": kappa(gold, full_label[reg]), "KTC 95%": f"[{lo:.3f}, {hi:.3f}]",
                        "Kappa mốc ngẫu nhiên": kappa(gold, full_rand[reg]), "KTC 95% (mốc)": f"[{lo0:.3f}, {hi0:.3f}]"})
    mc = []
    regs = list(REGIONS)
    for a, b in itertools.combinations(regs, 2):
        ca, cb = full_label[a] == gold, full_label[b] == gold
        n10, n01 = int((ca & ~cb).sum()), int((~ca & cb).sum())
        res = mcnemar([[int((ca & cb).sum()), n10], [n01, int((~ca & ~cb).sum())]], exact=False, correction=True)
        mc.append({"A": a, "B": b, "A đúng, B sai": n10, "A sai, B đúng": n01, "p": res.pvalue, "Có ý nghĩa (Bonferroni, 3 cặp)": res.pvalue < 0.05 / 3})
    for reg in regs:   # kiểm tra chéo so với mốc ngẫu nhiên trong cùng khu vực
        ca, cb = full_label[reg] == gold, full_rand[reg] == gold
        n10, n01 = int((ca & ~cb).sum()), int((~ca & cb).sum())
        res = mcnemar([[int((ca & cb).sum()), n10], [n01, int((~ca & ~cb).sum())]], exact=(n10 + n01) < 25, correction=True)
        mc.append({"A": f"{reg}: kiểm tra chéo", "B": f"{reg}: mốc ngẫu nhiên", "A đúng, B sai": n10, "A sai, B đúng": n01,
                   "p": res.pvalue, "Có ý nghĩa (Bonferroni, 3 cặp)": res.pvalue < 0.05 / 3})
    tci, tmc = pd.DataFrame(ci_rows), pd.DataFrame(mc)
    tci.round(4).to_csv("results/xcheck_regions_ci.csv", index=False, encoding="utf-8-sig")
    tmc.to_csv("results/xcheck_mcnemar.csv", index=False, encoding="utf-8-sig")
    out += ["## C. So sánh khu vực (nhãn sau kiểm tra chéo, không có người)\n", tci.round(3).to_markdown(index=False), "",
            tmc.assign(p=tmc.p.map(lambda v: f"{v:.2e}")).to_markdown(index=False), ""]

    # C3 + C4: biểu quyết liên khu vực, rồi người kiểm tra phần còn lại
    A = np.stack([accepted[r] for r in regs], axis=1)
    c3_label, c3_ok = np.full(len(pairs), "", dtype=object), np.zeros(len(pairs), bool)
    for i, row in enumerate(A):
        vals = [v for v in row if v]
        for lab in LABELS:
            if vals.count(lab) >= 2:
                c3_label[i], c3_ok[i] = lab, True
                break
    F = np.stack([full_label[r] for r in regs], axis=1)
    c3_full = []
    for i, row in enumerate(F):
        vals, cnt = np.unique(row, return_counts=True)
        c3_full.append(vals[cnt.argmax()] if cnt.max() >= 2 else row[rng.integers(0, 3)])
    c3_full = np.array(c3_full)
    c4 = np.where(c3_ok, c3_label, gold)
    rows3 = [
        {"Cấu hình": "C3 - biểu quyết 3 khu vực (không người)", "Chuyển cho người (%)": 0.0,
         "Kappa": kappa(gold, c3_full), "Macro-F1": macro_f1(gold, c3_full), "Accuracy (%)": (c3_full == gold).mean() * 100},
        {"Cấu hình": "C3 - chỉ các cặp được chấp nhận", "Chuyển cho người (%)": np.nan,
         "Kappa": kappa(gold[c3_ok], c3_label[c3_ok].astype(str)), "Macro-F1": macro_f1(gold[c3_ok], c3_label[c3_ok].astype(str)),
         "Accuracy (%)": (c3_label[c3_ok] == gold[c3_ok]).mean() * 100},
        {"Cấu hình": "C4 - C3 + người kiểm tra phần còn lại", "Chuyển cho người (%)": (~c3_ok).mean() * 100,
         "Kappa": kappa(gold, c4), "Macro-F1": macro_f1(gold, c4), "Accuracy (%)": (c4 == gold).mean() * 100},
    ]
    t3 = pd.DataFrame(rows3)
    t3.round(4).to_csv("results/xcheck_c3_c4.csv", index=False, encoding="utf-8-sig")
    out += ["## D. Biểu quyết liên khu vực (C3) và người kiểm tra (C4)\n",
            f"Cặp được chấp nhận tự động sau C3: {c3_ok.mean() * 100:.1f}%\n", t3.round(3).to_markdown(index=False), ""]

    # Biểu đồ đánh đổi: % chuyển cho người và Kappa
    fig, ax = plt.subplots(figsize=(7, 4.6))
    colors = {"Mỹ": "#2563EB", "Trung Quốc": "#DC2626", "Việt Nam/ĐNÁ": "#059669"}
    for _, r in tr.iterrows():
        ax.scatter(r["Chuyển cho người (%)"], r["Kappa sau kiểm tra chéo + người"], s=70, color=colors[r["Khu vực"]], label=f"C2 + người: {r['Khu vực']}")
    ax.scatter((~c3_ok).mean() * 100, kappa(gold, c4), s=110, marker="*", color="black", label="C3 + người (liên khu vực)")
    ax.scatter(0, kappa(gold, c3_full), s=70, marker="s", color="#6B7280", label="C3 không người")
    if os.path.exists("results/table5_vote_hitl.csv"):
        t5 = pd.read_csv("results/table5_vote_hitl.csv").sort_values("Chuyển cho người (%)")
        ax.plot(t5["Chuyển cho người (%)"], t5["Kappa"], "--o", color="#9CA3AF", ms=4, label="Biểu quyết 6 LLM theo ngưỡng (Bước 2)")
    ax.axhline(0.81, ls=":", color="black", lw=1)
    ax.text(1, 0.815, "người-người 0,81 (Vi-AbSQA, tham khảo)", fontsize=8)
    ax.set_xlabel("Tỷ lệ cặp chuyển cho người kiểm tra (%)"); ax.set_ylabel("Cohen's Kappa với nhãn người")
    ax.set_ylim(0.5, 1.0); ax.legend(fontsize=7.5, loc="lower right"); fig.tight_layout()
    fig.savefig("results/fig3_human_tradeoff.png", dpi=200); plt.close(fig)

    open("results/summary_xcheck.md", "w", encoding="utf-8").write("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
