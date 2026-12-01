"""OPS2 7.23: the T-1 training manifests read through the training loader's item path (CPU, no model).
For every row: the loader label (train/u8_store.U8Tensors.__getitem__ branches: ops2_view_path -> item_input; ops2_label_path ->
stored (i) input and the new label file) has the manifest's ops2_label_sha256; for the first 20 rows also the model input has
the row's ops2_input_sha256 (that of the (i-pc) item, whose clip it shares) or, for PURE first-pool PhysNet/RhythmFormer,
the stored input file has the manifest's input_sha256. Usage (main environment): t1_loader_check.py MANIFEST [...]"""
import csv
import hashlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'train'))
import u8_store as U  # noqa: E402


def fsha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


for m in sys.argv[1:]:
    rows = list(csv.DictReader(open(m, newline='')))
    b = rows[0]['model'] if rows[0].get('model') in ('PhysNet', 'RhythmFormer', 'FPm') else Path(m).name.split('_')[2]
    ok_y = ok_x = nx = 0
    for i, r in enumerate(rows):
        if r.get('ops2_view_path'):
            if i < 20:
                x, y = U.item_input(b, r)
                ok_x += U.npy_sha(x) == r['ops2_input_sha256']
                nx += 1
            else:
                y = U.model_input(b, np.zeros((int(r['chunk_length']), 1, 1, 3), np.uint8) if b == 'FPm' else
                                  U.read_array(r['ops2_view_path']), U.read_array(r['ops2_rawlabel_path']),
                                  0, int(r['chunk_length']))[1] if b != 'FPm' else \
                    U.model_input(b, np.zeros((int(r['chunk_length']), 1, 1, 3), np.uint8), U.read_array(r['ops2_rawlabel_path']),
                                  0, int(r['chunk_length']))[1]
        else:
            y = np.load(r['ops2_label_path'], allow_pickle=False)
            if i < 20:
                ok_x += fsha(r['input_path']) == r['input_sha256']
                nx += 1
        ok_y += U.npy_sha(np.ascontiguousarray(y, dtype=np.float32)) == r['ops2_label_sha256']
    print(Path(m).name, 'rows', len(rows), 'label sha equal', ok_y, 'input sha equal', ok_x, 'of', nx, flush=True)
