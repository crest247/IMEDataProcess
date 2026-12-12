import re
from pathlib import Path

import pandas as pd

B = Path(__file__).resolve().parent
SRC = B.parents[2] / "source" / "train-00000-of-00001-5fcf805680823132.parquet"
OUT = B / "output" / "lines.txt"
OUT.parent.mkdir(exist_ok=True)

df = pd.read_parquet(SRC, engine="pyarrow", columns=["conversations"])


zh_pat = re.compile(r"[㐀-䶿一-鿿]+")

n_lines = 0
with open(OUT, "w", encoding="utf-8") as f:
    for conv in df["conversations"]:
        if conv is None:
            continue
        for msg in conv:
            for seg in zh_pat.findall(msg["content"]):
                if len(seg) < 2:
                    continue
                f.write(seg + "\n")
                n_lines += 1

print("總行數:", n_lines)
