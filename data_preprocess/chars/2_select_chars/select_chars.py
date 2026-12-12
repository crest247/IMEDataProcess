import re
from pathlib import Path

B = Path(__file__).resolve().parent
R = B.parents[2] / 'source'
CNS = R / 'cns11643'


def lines(p):
    return [l for l in p.read_text(encoding='utf-8-sig').splitlines() if l]


uni = {}
for f in (CNS / 'MapingTables' / 'Unicode').glob('*.txt'):
    for l in lines(f):
        p = l.split()
        if len(p) >= 2:
            uni[p[0]] = int(p[1], 16)
zhuyin = {uni.get(l.split('\t')[0]) for l in lines(CNS / 'Properties' / 'CNS_phonetic.txt')}

seen, simp = set(), set()
for f in (R / 'unihan-database').glob('*.txt'):
    for l in lines(f):
        m = re.match(r'U\+([0-9A-F]{4,5})', l)
        if not m:
            continue
        c = int(m[1], 16)
        seen.add(c)
        if f.stem.endswith('Variant'):
            parts = l.split('\t')
            v = [int(x, 16) for x in re.findall(r'U\+([0-9A-F]{4,5})', parts[2] if len(parts) > 2 else '')]
            seen.update(v)
            if f.stem == 'kTraditionalVariant' and c not in v:
                simp.add(c)

base = {c for c in seen - simp if c in zhuyin and 0x4E00 <= c <= 0x9FFF}
extra = [ord(l.strip()) for l in lines(R / 'extra_43.txt')]
out = ''.join(map(chr, sorted(base | set(extra))))

path = B / 'output' / 'char_list.txt'
path.parent.mkdir(exist_ok=True)
with open(path, 'x', encoding='utf-8', newline='') as f:
    f.write(out)

got = path.read_bytes().decode('utf-8')
print('base', len(base), 'extra', len(extra), 'overlap', len(base & set(extra)))
print('chars', len(got), 'unique', len(set(got)), 'space', any(ch.isspace() for ch in got),
      'bom', got.startswith('﻿'), 'extra_in', sum(chr(c) in got for c in extra))
