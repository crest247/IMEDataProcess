import json
from collections import Counter
from pathlib import Path

B = Path(__file__).resolve().parent
SRC = B.parent / "4_combine" / "output" / "lines.jsonl"
REMOVED = B.parents[2] / "source" / "removed.tsv"
OUT = B / "output" / "lines.jsonl"
OUT.parent.mkdir(exist_ok=True)

removed = {}
with open(REMOVED, encoding="utf-8") as f:
    next(f)
    for line in f:
        n, reason, sent = line.rstrip("\n").split("\t", 2)
        removed[int(n)] = (reason, sent)

kept = dropped = 0
with open(SRC, encoding="utf-8") as fin, open(OUT, "w", encoding="utf-8") as fout:
    for n, line in enumerate(fin, 1):
        if n in removed:
            sent = "".join(json.loads(line)["words"])
            assert sent == removed[n][1], f"第 {n} 行與 removed.tsv 不符：{sent!r} != {removed[n][1]!r}"
            dropped += 1
            continue
        fout.write(line)
        kept += 1

assert dropped == len(removed), f"removed.tsv 有 {len(removed) - dropped} 個行號超出範圍"
print(f"讀入 {kept + dropped} 句，刪除 {dropped} 句，保留 {kept} 句 → {OUT}")
for reason, k in Counter(r for r, _ in removed.values()).most_common():
    print(f"  {reason}: {k}")
