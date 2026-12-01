"""OPS2 7.26b 2 (A12 E1): every row of the (i-D) training manifest read through the training loader's item path
(train/u8_store.item_input: stored (i) clip of the fetched B1 pool + the new (i-D) label): the model input has the row's
ops2_input_sha256 (that of the (i-pc) item, whose clip it shares) and the model label the row's ops2_label_sha256.
CPU only, no model. Exit 1 on any mismatch. Usage (main environment): e1_input_check.py BACKBONE"""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'train'))
import u8_store as U  # noqa: E402

b = sys.argv[1]
m = Path(__file__).resolve().parents[2] / 'cache' / 'a12' / 'pools' / f'UBFC_B1_{b}_iD_manifest.csv'
rows = list(csv.DictReader(open(m, newline='')))
ok_x = ok_y = 0
for i, r in enumerate(rows):
    x, y = U.item_input(b, r)
    ok_x += U.npy_sha(x) == r['ops2_input_sha256']
    ok_y += U.npy_sha(np.ascontiguousarray(y, dtype=np.float32)) == r['ops2_label_sha256']
    if i % 200 == 0:
        print(i, ok_x, ok_y, flush=True)
print(m.name, 'rows', len(rows), 'input sha equal', ok_x, 'label sha equal', ok_y, flush=True)
sys.exit(0 if ok_x == ok_y == len(rows) else 1)
