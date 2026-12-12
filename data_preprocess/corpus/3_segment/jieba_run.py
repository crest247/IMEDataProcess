import os
import sys
from multiprocessing import Pool

import jieba

HERE = os.path.dirname(os.path.abspath(__file__))
IN_PATH = os.path.join(HERE, "..", "2_add_bpmf", "output", "lines_bopomofo.tsv")
DICT_PATH = os.path.join(HERE, "..", "..", "..", "source", "dict.txt.big")
WORKERS = max(1, (os.cpu_count() or 2) - 1)
CHUNK = 5000


def _init():
    if os.path.exists(DICT_PATH):
        jieba.set_dictionary(DICT_PATH)
    jieba.initialize()


def _seg(batch):
    out, fallback = [], 0
    for sent in batch:
        words = jieba.lcut(sent)
        if "".join(words) != sent:
            words, fallback = [sent], fallback + 1
        out.append(" ".join(words))
    return out, fallback


def _read(limit):
    batch = []
    with open(IN_PATH, encoding="utf-8") as f:
        for n, line in enumerate(f):
            if limit and n >= limit:
                break
            batch.append(line.rstrip("\n").split("\t", 1)[0])
            if len(batch) == CHUNK:
                yield batch
                batch = []
    if batch:
        yield batch


def main():
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    out_path = os.path.join(HERE, "output", "lines_seg_test.txt" if limit else "lines_seg.txt")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    print("字典：", DICT_PATH if os.path.exists(DICT_PATH) else "jieba 內建", flush=True)

    total = fallback_total = 0
    with open(out_path, "w", encoding="utf-8") as out, Pool(WORKERS, initializer=_init) as pool:
        for lines, fb in pool.imap(_seg, _read(limit)):
            out.write("\n".join(lines) + "\n")
            total += len(lines)
            fallback_total += fb
            if total % (CHUNK * 40) < CHUNK:
                print(f"  {total} 行", flush=True)
    print(f"完成：{total} 行 → {out_path}（fallback {fallback_total} 行）", flush=True)


if __name__ == "__main__":
    main()
