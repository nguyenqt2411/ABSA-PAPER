"""
BƯỚC 1 - Chuẩn bị dữ liệu và prompt (chạy trên laptop, không cần GPU).

Đầu vào : data/Dev_aspect_sentiment.csv, data/Test_aspect_sentiment.csv
Đầu ra  : prepared/test_reviews.jsonl   - mỗi dòng một review Test + danh sách khía cạnh + nhãn người
          prepared/prompt_config.json   - hướng dẫn gán nhãn + ví dụ mẫu (dùng chung cho MỌI LLM)
          prepared/prompt_preview.txt   - prompt hoàn chỉnh của 1 review để đọc kiểm tra

Chạy:  python 01_prepare_data.py
"""
import json
import random
from pathlib import Path

import pandas as pd

SEED = 42
K_PER_ASPECT = 2          # số ví dụ mẫu tối thiểu cho mỗi khía cạnh (Thin et al., 2024 dùng k = 1 hoặc 3)
MIN_LEN, MAX_LEN = 30, 200  # chỉ chọn review ngắn làm ví dụ để prompt không quá dài

DATA = Path("data")
OUT = Path("prepared")
OUT.mkdir(exist_ok=True)

LABELS = ["Positive", "Negative", "Neutral"]

# Mô tả ngắn từng khía cạnh. Cần đối chiếu lại với hướng dẫn gán nhãn gốc của UIT-ViSFD.
ASPECTS = {
    "SCREEN": "màn hình (kích thước, độ nét, màu sắc, độ sáng)",
    "CAMERA": "camera (chụp ảnh, quay phim, chất lượng ảnh)",
    "FEATURES": "tính năng (vân tay, nhận diện khuôn mặt, wifi, sóng, cảm ứng, loa...)",
    "BATTERY": "pin (dung lượng, thời gian dùng, tốc độ sạc, nóng khi sạc)",
    "PERFORMANCE": "hiệu năng (tốc độ, độ mượt, chơi game, giật lag, nóng máy)",
    "STORAGE": "bộ nhớ (dung lượng lưu trữ, RAM, thẻ nhớ)",
    "DESIGN": "thiết kế (kiểu dáng, màu sắc, chất liệu, cảm giác cầm)",
    "PRICE": "giá (giá bán, mức độ đáng tiền)",
    "GENERAL": "đánh giá chung về sản phẩm",
    "SER&ACC": "dịch vụ và phụ kiện (nhân viên, giao hàng, bảo hành, sạc, tai nghe, ốp...)",
}

INSTRUCTION = (
    "Bạn là chuyên gia phân tích cảm xúc trong các đánh giá điện thoại bằng tiếng Việt.\n"
    "Nhiệm vụ: với mỗi khía cạnh được liệt kê, xác định cảm xúc của người viết đối với khía cạnh đó.\n\n"
    "Các khía cạnh:\n"
    + "\n".join(f"- {k}: {v}" for k, v in ASPECTS.items())
    + "\n\nCác nhãn cảm xúc hợp lệ:\n"
    "- Positive: khen, hài lòng\n"
    "- Negative: chê, không hài lòng\n"
    "- Neutral: trung tính, bình thường, vừa khen vừa chê, hoặc không rõ khen hay chê\n\n"
    "Quy tắc:\n"
    "1. Chỉ dựa vào nội dung đánh giá, không suy diễn thêm.\n"
    "2. Chỉ trả lời cho đúng các khía cạnh được yêu cầu.\n"
    "3. Chỉ trả về một đối tượng JSON, không giải thích. Khóa là tên khía cạnh, giá trị là một trong ba nhãn: "
    '"Positive", "Negative", "Neutral".'
)


def user_turn(comment: str, aspects: list[str]) -> str:
    return f"Đánh giá: {comment}\nKhía cạnh cần phân loại: {', '.join(aspects)}"


def to_reviews(df: pd.DataFrame) -> list[dict]:
    order = list(ASPECTS)
    rows = []
    for rid, g in df.groupby("review_id", sort=True):
        gold = dict(zip(g["aspect"], g["sentiment"]))
        aspects = [a for a in order if a in gold]
        rows.append({"review_id": int(rid), "comment": " ".join(str(g["comment"].iloc[0]).split()),
                     "aspects": aspects, "gold": {a: gold[a] for a in aspects}})
    return rows


def pick_fewshot(dev_reviews: list[dict]) -> list[dict]:
    """Chọn tham lam: mỗi khía cạnh xuất hiện >= K lần, cố gắng đủ cả 3 nhãn cho mỗi khía cạnh."""
    rng = random.Random(SEED)
    cands = [r for r in dev_reviews if MIN_LEN <= len(r["comment"]) <= MAX_LEN]
    rng.shuffle(cands)
    need_aspect = {a: K_PER_ASPECT for a in ASPECTS}
    need_pair = {(a, l) for a in ASPECTS for l in LABELS}
    chosen = []
    while any(v > 0 for v in need_aspect.values()) and cands:
        def score(r):
            s = sum(2 for a, l in r["gold"].items() if (a, l) in need_pair)
            s += sum(1 for a in r["gold"] if need_aspect[a] > 0)
            return s - len(r["comment"]) / 1000
        best = max(cands, key=score)
        if score(best) <= 0:
            break
        cands.remove(best)
        chosen.append(best)
        for a, l in best["gold"].items():
            need_aspect[a] -= 1
            need_pair.discard((a, l))
    return chosen


def main():
    dev = to_reviews(pd.read_csv(DATA / "Dev_aspect_sentiment.csv"))
    test = to_reviews(pd.read_csv(DATA / "Test_aspect_sentiment.csv"))

    fewshot = pick_fewshot(dev)
    examples = [{"review_id": r["review_id"], "user": user_turn(r["comment"], r["aspects"]),
                 "assistant": json.dumps(r["gold"], ensure_ascii=False)} for r in fewshot]

    cfg = {"version": "v1", "seed": SEED, "k_per_aspect": K_PER_ASPECT, "labels": LABELS,
           "aspects": ASPECTS, "instruction": INSTRUCTION, "examples": examples,
           "user_template": "Đánh giá: {comment}\nKhía cạnh cần phân loại: {aspects}"}
    (OUT / "prompt_config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    with open(OUT / "test_reviews.jsonl", "w", encoding="utf-8") as f:
        for r in test:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Bản xem trước prompt của review Test đầu tiên
    lines = ["[USER]\n" + INSTRUCTION + "\n\n" + examples[0]["user"], "[ASSISTANT]\n" + examples[0]["assistant"]]
    for e in examples[1:]:
        lines += ["[USER]\n" + e["user"], "[ASSISTANT]\n" + e["assistant"]]
    lines.append("[USER]\n" + user_turn(test[0]["comment"], test[0]["aspects"]))
    preview = "\n\n".join(lines)
    (OUT / "prompt_preview.txt").write_text(preview, encoding="utf-8")

    cover = {a: sum(a in r["gold"] for r in fewshot) for a in ASPECTS}
    labs = {l: sum(v == l for r in fewshot for v in r["gold"].values()) for l in LABELS}
    print(f"Review Test         : {len(test)}  |  cặp khía cạnh-cảm xúc: {sum(len(r['aspects']) for r in test)}")
    print(f"Ví dụ mẫu (từ Dev)   : {len(fewshot)} review")
    print(f"  số lần mỗi khía cạnh: {cover}")
    print(f"  số nhãn trong ví dụ : {labs}")
    print(f"Độ dài prompt        : {len(preview)} ký tự")
    print("Đã ghi: prepared/test_reviews.jsonl, prepared/prompt_config.json, prepared/prompt_preview.txt")


if __name__ == "__main__":
    main()
