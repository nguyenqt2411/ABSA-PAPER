# So sánh chất lượng gán nhãn của các nhóm LLM theo khu vực với nhãn người trong ABSA tiếng Việt

Mã nguồn, prompt và nhãn do LLM tạo ra cho bài báo môn IS6103 (Chuyên đề nghiên cứu về Hệ thống thông tin, Trường ĐH Công nghệ Thông tin – ĐHQG-HCM).

Tác giả: Nguyễn Quang Trưởng (26848241@grad.uit.edu.vn)

## Tóm tắt thiết kế

- **Bài toán:** phân loại cảm xúc theo khía cạnh cho trước (ACSC): Positive / Negative / Neutral, 10 khía cạnh.
- **Dữ liệu:** tập kiểm tra UIT-ViSFD (2.187 review, 6.722 cặp khía cạnh–cảm xúc), giữ nguyên phân bố gốc.
- **Mô hình (7–9B, mã nguồn mở, lượng tử hóa 4-bit NF4):**

| Khu vực | Mô hình |
|---|---|
| Mỹ | `meta-llama/Llama-3.1-8B-Instruct`, `google/gemma-2-9b-it` |
| Trung Quốc | `Qwen/Qwen2.5-7B-Instruct`, `THUDM/glm-4-9b-chat-hf` |
| Việt Nam/ĐNÁ | `SeaLLMs/SeaLLMs-v3-7B-Chat`, `vilm/vinallama-7b-chat` |

- **Prompt:** một prompt tiếng Việt cố định (v1) + 8 ví dụ mẫu lấy từ tập Dev (seed 42), giải mã tất định, đầu ra JSON.
- **Đánh giá:** Cohen's Kappa với nhãn người, Macro-F1, KTC 95% bằng bootstrap theo review, McNemar + Bonferroni.
- **Kết hợp LLM – người:** C2 kiểm tra chéo hai mô hình cùng khu vực, C3 biểu quyết 3 khu vực, C4 chuyển phần còn lại cho người; quy tắc chấp nhận khi ≥ k/6 LLM đồng ý.
- **Mốc tham chiếu:** TF-IDF + SVM, TF-IDF + LightGBM học từ nhãn người của tập Train.

## Cấu trúc thư mục

```
00_convert_uit_visfd.py     Bước 0: chuyển UIT-ViSFD gốc về data/*_aspect_sentiment.csv
01_prepare_data.py          Bước 1: tạo prepared/test_reviews.jsonl và prompt_config.json
02_llm_annotation.ipynb     Bước 2: gán nhãn bằng một LLM (Kaggle, GPU T4); đổi MODEL_ID cho từng mô hình
03_cross_check.ipynb        Bước 3: kiểm tra chéo các cặp bất đồng giữa hai mô hình cùng khu vực
04_evaluate.py              Bước 4: Kappa, Macro-F1, KTC, McNemar, bảng và hình
05_evaluate_crosscheck.py   Bước 4b: đánh giá kiểm tra chéo, biểu quyết, người kiểm tra (C2–C4)
06_baseline_tfidf.py        Bước 5: mốc tham chiếu TF-IDF + SVM / LightGBM
prepared/                   prompt_config.json (prompt v1 + 8 ví dụ mẫu), prompt_preview.txt
results_raw/                nhãn của 6 LLM (preds_*.jsonl) và nhật ký chạy (meta_*.json, có commit mô hình)
results_xcheck/             kết quả kiểm tra chéo (6 chiều hỏi lại)
results_baseline/           dự đoán của TF-IDF + SVM / LightGBM
results/                    các bảng (.csv), tóm tắt (.md) và hình
```

Các file `preds_*.jsonl` chỉ chứa `review_id` và nhãn dự đoán (kèm đầu ra thô của mô hình), không chứa nội dung review.

## Dữ liệu

Bộ dữ liệu UIT-ViSFD **không** được đưa vào repo. Vui lòng tải từ nguồn chính thức của nhóm tác giả (Luc Phan và cộng sự, KSEM 2021) và tuân theo điều khoản sử dụng của bộ dữ liệu. Sau khi tải:

```bash
python 00_convert_uit_visfd.py <thư_mục_UIT-ViSFD>   # tạo data/Train|Dev|Test_aspect_sentiment.csv
```

## Chạy lại

```bash
pip install -r requirements.txt
python 01_prepare_data.py            # tạo prompt và tập kiểm tra
# Bước 2–3: mở notebook trên Kaggle (bật GPU T4), thêm HF_TOKEN vào Kaggle Secrets,
#           đổi MODEL_ID, chạy lần lượt 6 mô hình; tải results_raw/ và results_xcheck/ về
python 04_evaluate.py
python 05_evaluate_crosscheck.py
python 06_baseline_tfidf.py
```

Không đưa token Hugging Face vào code; notebook đọc token từ Kaggle Secrets (`HF_TOKEN`).

## Kết quả chính (tập kiểm tra, 6.722 cặp)

| Mô hình | Kappa [KTC 95%] | Macro-F1 |
|---|---|---|
| Gemma-2-9B | 0,724 [0,709; 0,738] | 0,724 |
| Llama-3.1-8B | 0,709 [0,693; 0,724] | 0,687 |
| SeaLLMs-v3-7B | 0,701 [0,684; 0,717] | 0,712 |
| Qwen2.5-7B | 0,691 [0,675; 0,707] | 0,684 |
| GLM-4-9B | 0,632 [0,615; 0,650] | 0,606 |
| VinaLLaMA-7B | 0,566 [0,547; 0,584] | 0,601 |
| TF-IDF + SVM (nhãn người) | 0,724 [0,707; 0,740] | 0,760 |

Chấp nhận khi ≥ 5/6 LLM đồng ý và chuyển 15,1% số cặp còn lại cho người: Kappa 0,847.
