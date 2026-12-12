import glob
import os
import site
import sys
import time
from pathlib import Path


if "_G2PW_REEXEC" not in os.environ:
    nv = os.path.join(site.getsitepackages()[0], "nvidia")
    libs = sorted(glob.glob(os.path.join(nv, "*", "lib")))
    env = dict(os.environ, _G2PW_REEXEC="1",
               LD_LIBRARY_PATH=":".join(libs + [os.environ.get("LD_LIBRARY_PATH", "")]))
    os.execve(sys.executable, [sys.executable] + sys.argv, env)

import torch
import onnxruntime as ort

_orig_session = ort.InferenceSession


def _cuda_session(path, sess_options=None, providers=None, **kw):
    return _orig_session(
        path, sess_options=sess_options,
        providers=providers or ["CUDAExecutionProvider", "CPUExecutionProvider"], **kw)


ort.InferenceSession = _cuda_session

from g2pw import G2PWConverter

B = Path(__file__).resolve().parent
IN_PATH = B.parent / "1_extract_zh" / "output" / "lines.txt"
MODEL_DIR = B.parents[2] / "source" / "G2PWModel"
PARTS_DIR = B / "output" / "parts"
OUT_FINAL = B / "output" / "lines_bopomofo.tsv"
CHUNK = 100_000
BATCH_SIZE = 512

limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
if limit:
    PARTS_DIR, OUT_FINAL = B / "output" / "parts_test", B / "output" / "lines_bopomofo_test.tsv"
PARTS_DIR.mkdir(parents=True, exist_ok=True)

with open(IN_PATH, encoding="utf-8") as f:
    lines = list(dict.fromkeys(l.rstrip("\n") for l in f if l.strip()))
if limit:
    lines = lines[:limit]
print(f"不重複行數：{len(lines)}", flush=True)

conv = G2PWConverter(model_dir=str(MODEL_DIR) + "/", style="bopomofo", batch_size=BATCH_SIZE,
                     num_workers=4, turnoff_tqdm=True, enable_non_tradional_chinese=True)
prov = conv.session_g2pw.get_providers()
print("providers:", prov, flush=True)
assert prov[0] == "CUDAExecutionProvider", "沒有用到 GPU，中止"


n_chunks = (len(lines) + CHUNK - 1) // CHUNK
t0 = time.time()
n_dropped = 0
for ci in range(n_chunks):
    part = PARTS_DIR / f"part_{ci:05d}.tsv"
    chunk = lines[ci * CHUNK:(ci + 1) * CHUNK]
    if part.exists():
        continue
    t = time.time()
    results = conv(chunk)
    tmp = part.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for s, r in zip(chunk, results):
            if any(x is None for x in r):
                n_dropped += 1
                continue
            f.write(f"{s}\t{' '.join(r)}\n")
    os.replace(tmp, part)
    print(f"[{ci + 1}/{n_chunks}] {len(chunk)} 句 {time.time() - t:.0f}s "
          f"累計 {(time.time() - t0) / 60:.1f} 分鐘", flush=True)

with open(OUT_FINAL, "w", encoding="utf-8") as out:
    for ci in range(n_chunks):
        with open(PARTS_DIR / f"part_{ci:05d}.tsv", encoding="utf-8") as f:
            out.write(f.read())
print(f"完成 → {OUT_FINAL}（本次因無注音而丟棄 {n_dropped} 句）", flush=True)
