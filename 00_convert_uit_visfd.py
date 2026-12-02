"""
BƯỚC 0 - Chuyển UIT-ViSFD về dạng một dòng cho mỗi cặp (review, khía cạnh).

Đầu vào : thư mục chứa Train.csv, Dev.csv, Test.csv của UIT-ViSFD, trong đó cột `label`
          có dạng "{SCREEN#Positive};{CAMERA#Negative};..." và cột `comment` là nội dung review.
Đầu ra  : data/{Train,Dev,Test}_aspect_sentiment.csv với các cột review_id, comment, aspect, sentiment.
          Khía cạnh OTHERS bị loại (nghiên cứu dùng 10 khía cạnh còn lại).

Chạy:  python 00_convert_uit_visfd.py <thư_mục_UIT-ViSFD>
Lưu ý: nếu bản bạn tải về có tên cột khác, sửa hai hằng COMMENT_COL và LABEL_COL bên dưới.
"""
import re
import sys
from pathlib import Path

import pandas as pd

COMMENT_COL, LABEL_COL = "comment", "label"
SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "uit_visfd")
OUT = Path("data")
OUT.mkdir(exist_ok=True)

for split in ["Train", "Dev", "Test"]:
    df = pd.read_csv(SRC / f"{split}.csv")
    rows = []
    for rid, r in df.reset_index(drop=True).iterrows():
        for asp, sent in re.findall(r"\{([^#}]+)#([^}]+)\}", str(r[LABEL_COL])):
            if asp != "OTHERS":
                rows.append((rid, r[COMMENT_COL], asp, sent))
    out = pd.DataFrame(rows, columns=["review_id", "comment", "aspect", "sentiment"])
    out.to_csv(OUT / f"{split}_aspect_sentiment.csv", index=False, encoding="utf-8")
    print(split, len(df), "review,", len(out), "cặp")
