"""把語料 lines.jsonl 統計成「單位的次數」。輸出 output/chars.csv 和 output/units.csv。

用法：python3 count_units.py

單位 = 一個詞，或一個單字。一字詞就是單字，只有一個單位，不是兩個。
單位的身分 = 文字 ＋ 每個字的 (聲母, 韻母, 聲調)。

單位次數（units.csv 的 count）：
  這個單位當一個詞出現幾次；單字再加上「在兩字以上的詞裡面當一個字」出現幾次。

輸出：
  chars.csv    char_id, initial, remain, tone
  units.csv    id, unit, char_ids, count          （id 依次數由高到低）
"""
import csv
import json
import os
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "..", "corpus", "5_filter", "output", "lines.jsonl")
OUT = os.path.join(HERE, "output")


def log(msg):
    print(msg, flush=True)


class Stat:
    def __init__(self):
        self.ids = {}          # (文字, 字類 id 們) -> 單位 id
        self.info = []         # 單位 id -> (文字, 字類 id 們)
        self.cnt = []          # 單位 id -> 次數
        self.triples = []      # 字類 id -> (聲母, 韻母, 聲調)
        self.tid = {}
        self.n_mismatch = 0    # 詞的字數跟字類數對不上（不拆開，只當一個詞算）

    def char_id(self, triple):
        c = self.tid.get(triple)
        if c is None:
            c = len(self.triples)
            self.tid[triple] = c
            self.triples.append(triple)
        return c

    def unit(self, text, cids):
        key = (text, cids)
        u = self.ids.get(key)
        if u is None:
            u = len(self.info)
            self.ids[key] = u
            self.info.append(key)
            self.cnt.append(0)
        return u

    def add_sentence(self, words):
        """words = [(詞, (字類 id, ...)), ...]"""
        for text, cids in words:
            n = len(cids)
            wid = self.unit(text, cids)
            self.cnt[wid] += 1                       # 當一個詞
            if n >= 2:
                if len(text) != n:
                    self.n_mismatch += 1             # 字數對不上，不拆
                else:
                    for i in range(n):
                        self.cnt[self.unit(text[i], (cids[i],))] += 1   # 在詞裡面當一個字


def sentences(path, stat):
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            sent = []
            for word, ini, rem, pron in zip(d["words"], d["bpmf_1"], d["bpmf_remain"], d["bpmf_pron"]):
                cids = tuple(stat.char_id((a, b, t)) for a, b, t in zip(ini, rem, pron))
                sent.append((word, cids))
            yield sent


def write_out(stat, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    # 字類 id 依 (聲母, 韻母, 聲調) 排序重編
    corder = sorted(range(len(stat.triples)), key=lambda i: stat.triples[i])
    cnew = [0] * len(stat.triples)
    for rank, i in enumerate(corder):
        cnew[i] = rank
    # 單位依次數由高到低重編 id
    order = sorted(range(len(stat.info)), key=lambda u: (-stat.cnt[u], u))

    with open(os.path.join(out_dir, "chars.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["char_id", "initial", "remain", "tone"])
        for rank, i in enumerate(corder):
            w.writerow([rank, *stat.triples[i]])

    with open(os.path.join(out_dir, "units.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "unit", "char_ids", "count"])
        for rank, u in enumerate(order):
            text, cids = stat.info[u]
            w.writerow([rank, text, " ".join(str(cnew[c]) for c in cids), stat.cnt[u]])


def main():
    t0 = time.time()
    stat = Stat()
    n = 0
    for sent in sentences(SRC, stat):
        stat.add_sentence(sent)
        n += 1
        if n % 200000 == 0:
            log(f"  讀入 {n} 句，{len(stat.info)} 個單位，{time.time() - t0:.0f}s")
    log(f"讀完：{n} 句，{len(stat.info)} 個單位，字數對不上的詞 {stat.n_mismatch} 次，{time.time() - t0:.0f}s")
    write_out(stat, OUT)
    log(f"完成 → {OUT}")
    for name in ("chars.csv", "units.csv"):
        link = os.path.join(HERE, "..", "..", "..", "preprocessed", name)
        os.makedirs(os.path.dirname(link), exist_ok=True)
        if os.path.lexists(link):
            os.remove(link)
        os.symlink(os.path.relpath(os.path.join(OUT, name), os.path.dirname(link)), link)


if __name__ == "__main__":
    main()
