import json
import os
import subprocess
from pathlib import Path

B = Path(__file__).resolve().parent
SRC = B.parent / "5_filter" / "output" / "lines.jsonl"
OUT = B / "output" / "lines.jsonl.xz"
OUT.parent.mkdir(exist_ok=True)
RENAME = {"words": "units", "bpmf_1": "initial", "bpmf_remain": "remain", "bpmf_pron": "tone"}

n = 0
with open(OUT, "wb") as fout:
    xz = subprocess.Popen(["xz", "-9", "-T0", "-c"], stdin=subprocess.PIPE, stdout=fout)
    with open(SRC, encoding="utf-8") as fin:
        for line in fin:
            d = json.loads(line)
            out = json.dumps({RENAME[k]: v for k, v in d.items()}, ensure_ascii=False, separators=(",", ":")) + "\n"
            xz.stdin.write(out.encode("utf-8"))
            n += 1
    xz.stdin.close()
    if xz.wait() != 0:
        raise SystemExit("xz 壓縮失敗")
print(f"{n} 句 → {OUT}")

link = B.parents[2] / "preprocessed" / OUT.name
link.parent.mkdir(exist_ok=True)
link.unlink(missing_ok=True)
link.symlink_to(os.path.relpath(OUT, link.parent))
