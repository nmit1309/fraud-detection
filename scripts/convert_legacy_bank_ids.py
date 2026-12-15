"""Đổi cột bank của CSV local-only cũ từ 1-5 sang 0-4, các cột khác giữ nguyên từng ký tự.

Chạy: python scripts/convert_legacy_bank_ids.py results/legacy/e1_local_alpha100_pure.csv
Chạy lại lần hai không đổi gì. Bản gốc còn trong lịch sử git.
"""
import sys

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")  # console Windows mặc định không in được tiếng Việt
for path in sys.argv[1:]:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    ids = set(df["bank"])
    if ids == set("01234"):
        print("Đã là 0-4, bỏ qua:", path)
        continue
    if ids != set("12345"):
        raise SystemExit(f"{path}: cột bank không phải 1-5: {sorted(ids)}")
    df["bank"] = (df["bank"].astype(int) - 1).astype(str)
    df.to_csv(path, index=False)
    print("Đã đổi sang 0-4:", path)
