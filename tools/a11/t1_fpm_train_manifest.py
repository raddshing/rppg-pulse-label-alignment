"""OPS2 7.23 4: training manifest of PURE first-pool FactorizePhys (i-M). The labels of tools/a11/t1_labels_v2.py
(cache/a11/pools/PURE_first_FPm_iM_manifest.csv) were made from the rows of cache/pools_i/FPm_i_d_all_manifest.csv, whose clip
files were removed; the clips are those of the 7.04 regeneration fetched from Drive (FPm_i-pc_704regen: cache/pools_i_704/
FPm_i_d_all_manifest.csv; every item's model-input and label SHA-256 equal to the first pool). Only ops2_view_path is taken
from the 7.04 manifest (same chunk and augmentation index). Writes cache/a11/pools/PURE_first_FPm_iM_train_manifest.csv."""
import csv
import sys
from pathlib import Path

W = Path(__file__).resolve().parents[2]
src = W / 'cache' / 'a11' / 'pools' / 'PURE_first_FPm_iM_manifest.csv'
out = W / 'cache' / 'a11' / 'pools' / 'PURE_first_FPm_iM_train_manifest.csv'
if out.exists():
    sys.exit('exists')
k = lambda r: (r['chunk_id'], r['augmentation_index'])
regen = {k(r): r for r in csv.DictReader(open(W / 'cache' / 'pools_i_704' / 'FPm_i_d_all_manifest.csv', newline=''))}
rows = list(csv.DictReader(open(src, newline='')))
for r in rows:
    g = regen[k(r)]
    assert g['ops2_input_sha256'] == r['ops2_input_sha256'] and g['target_HR'] == r['target_HR'] and Path(g['ops2_view_path']).is_file()
    r['ops2_view_path'] = g['ops2_view_path']
with open(out, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(len(rows), 'rows')
