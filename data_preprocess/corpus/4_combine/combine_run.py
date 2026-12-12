import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TSV = os.path.join(HERE, "..", "2_add_bpmf", "output", "lines_bopomofo.tsv")
SEG = os.path.join(HERE, "..", "3_segment", "output", "lines_seg.txt")
TOKEN = re.compile(r"^([ㄅ-ㄯㄧ-ㄩ]+)([1-5])$")

limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
out_path = os.path.join(HERE, "output", "lines_test.jsonl" if limit else "lines.jsonl")
os.makedirs(os.path.dirname(out_path), exist_ok=True)

n = 0
with open(TSV, encoding="utf-8") as ft, open(SEG, encoding="utf-8") as fs, \
        open(out_path, "w", encoding="utf-8") as out:
    for n, (lt, ls) in enumerate(zip(ft, fs), 1):
        if limit and n > limit:
            n -= 1
            break
        sent, _, zy = lt.rstrip("\n").partition("\t")
        words = ls.rstrip("\n").split(" ")
        toks = zy.split(" ")
        assert "".join(words) == sent, (n, sent, words)
        assert len(toks) == len(sent), (n, sent, toks)
        b1, rem, pron, i = [], [], [], 0
        for w in words:
            a, b, c = [], [], []
            for tok in toks[i:i + len(w)]:
                m = TOKEN.match(tok)
                assert m, (n, sent, tok)
                a.append(m.group(1)[0]); b.append(m.group(1)[1:]); c.append(int(m.group(2)))
            b1.append(a); rem.append(b); pron.append(c)
            i += len(w)
        out.write(json.dumps({"words": words, "bpmf_1": b1, "bpmf_remain": rem, "bpmf_pron": pron},
                             ensure_ascii=False, separators=(",", ":")) + "\n")
    else:

        if not limit:
            assert ft.readline() == "" and fs.readline() == "", "兩個輸入行數不同"
print(f"完成：{n} 行 → {out_path}")
