import csv
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
CNS = HERE.parents[2] / 'source/cns11643'
TONES = {'ˊ': 2, 'ˇ': 3, 'ˋ': 4}
# CNS 沒有注音的字，手動補
MANUAL = {'亠': ['ㄊㄡˊ'], '冫': ['ㄅㄧㄥ'], '勹': ['ㄅㄠ'], '〇': ['ㄌㄧㄥˊ']}


# CNS 碼 -> 注音
phonetic = defaultdict(list)
for line in open(CNS / 'Properties' / 'CNS_phonetic.txt', encoding='utf-8-sig'):
    p = line.rstrip('\r\n').split('\t')
    if len(p) >= 2:
        phonetic[p[0]].append(p[1])

# 字 -> CNS 碼
uni2cns = defaultdict(list)
for path in sorted((CNS / 'MapingTables' / 'Unicode').glob('*.txt')):
    for line in open(path, encoding='utf-8-sig'):
        p = line.split()
        if len(p) >= 2:
            uni2cns[chr(int(p[1], 16))].append(p[0])

# 字 -> mc_bpmf.txt 的注音，聲調是尾巴的數字
mc = defaultdict(list)
for line in open(HERE.parent / '1_make_mc_bpmf/output/mc_bpmf.txt', encoding='utf-8-sig'):
    p = line.split()
    if len(p) >= 2:
        mc[p[0]].append((p[1][0], p[1][1:-1], int(p[1][-1])))


def split_zhuyin(z):
    if z[0] == '˙':
        tone, core = 5, z[1:]
    elif z[-1] in TONES:
        tone, core = TONES[z[-1]], z[:-1]
    else:
        tone, core = 1, z
    return core[0], core[1:], tone


# 去掉重複的字，保留第一次出現的位置
text = (HERE.parent / '2_select_chars/output/char_list.txt').read_text(encoding='utf-8')
chars = list(dict.fromkeys(c for c in text if not c.isspace()))

rows, skipped = [], []
for c in chars:
    seen = []
    for code in uni2cns.get(c, []):
        for z in phonetic.get(code, []):
            r = split_zhuyin(z)
            if r not in seen:
                seen.append(r)
    for z in MANUAL.get(c, []):
        r = split_zhuyin(z)
        if r not in seen:
            seen.append(r)
    for r in mc.get(c, []):
        if r not in seen:
            seen.append(r)
    if not seen:
        skipped.append(c)
    rows.extend((c,) + r for r in seen)

(HERE / 'output').mkdir(exist_ok=True)
with open(HERE / 'output' / 'char_bpmf.csv', 'w', encoding='utf-8', newline='') as f:
    w = csv.writer(f, lineterminator='\n')
    w.writerow(['char', 'initial', 'remain', 'tone'])
    w.writerows(rows)
print(f'字數 {len(chars)}，行數 {len(rows)}，沒有讀音 {len(skipped)}：{"".join(skipped)}')
