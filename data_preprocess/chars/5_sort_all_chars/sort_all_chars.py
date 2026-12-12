import csv
import os
from collections import defaultdict
from pathlib import Path

B = Path(__file__).resolve().parent

# 音節 (initial, remain, tone) -> chars.csv 編號
syl_id = {}
for r in csv.DictReader(open(B.parent / '4_count_units' / 'output' / 'chars.csv', encoding='utf-8')):
    syl_id[(r['initial'], r['remain'], r['tone'])] = int(r['char_id'])

# (字, 音節編號) -> 單字詞 count
freq = defaultdict(int)
for u in csv.DictReader(open(B.parent / '4_count_units' / 'output' / 'units.csv', encoding='utf-8')):
    if len(u['unit']) == 1 and u['char_ids'].isdigit():
        freq[(u['unit'], int(u['char_ids']))] += int(u['count'])


# 讀音群組順序：注音符號的編碼大小，tone 用數字比
def gkey(r):
    return (r['initial'], r['remain'], int(r['tone']))


rows = list(csv.DictReader(open(B.parent / '3_add_bpmf' / 'output' / 'char_bpmf.csv', encoding='utf-8-sig', newline='')))
hit, miss = [], []
for r in rows:
    sid = syl_id.get((r['initial'], r['remain'], r['tone']))
    c = freq.get((r['char'], sid)) if sid is not None else None
    if c is None:
        miss.append(r)
    else:
        hit.append((c, r))
# 有 count 的在前（同讀音內 count 大的在前），沒有的在後；sort 為穩定排序，其餘保持原順序
hit.sort(key=lambda t: (gkey(t[1]), -t[0]))
miss.sort(key=gkey)
out = [t[1] for t in hit] + miss

(B / 'output').mkdir(exist_ok=True)
with open(B / 'output' / 'all_chars.csv', 'w', encoding='utf-8', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['char', 'initial', 'remain', 'tone'], lineterminator='\n')
    w.writeheader()
    w.writerows(out)
print('rows', len(rows), 'hit', len(hit), 'miss', len(miss), 'out', len(out))

link = B.parents[2] / 'preprocessed' / 'all_chars.csv'
link.parent.mkdir(exist_ok=True)
link.unlink(missing_ok=True)
link.symlink_to(os.path.relpath(B / 'output' / 'all_chars.csv', link.parent))
