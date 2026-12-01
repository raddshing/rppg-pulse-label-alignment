"""OPS2 7.23 5.1 (sensitivity 2) and the 7.23 incident: re-inference of the 21 rule-4 checkpoints on the 42 as-distributed
UBFC-rPPG videos through the rule-4 path, into a new folder, and its cell-by-cell comparison with the stored rule-4 outputs.

The 7.23 toolbox run (tools/a11/i1_toolbox.py, first version) replaced 32 UBFC files of cache/rule4/waveforms/distributed/
rule4 (the first 32 in folder order) with toolbox-only files; the remaining 10 UBFC files, the window readouts
outputs/rule4/preds_distributed.csv.gz and the other conditions are unchanged.
Commands:
  infer    tools/rule4_infer.py path (b1/mcd_infer.job, models() = the 21 checkpoints, span (frames - 1) / 30), the 42 UBFC
           recordings, written to cache/a11/i1_rule4_rerun/waveforms/distributed/rule4 (mcd_infer.CACHE set in every worker
           after rule4_infer's import and checked; the rule-4 folder is checked unchanged at the end).
  compare  (1) the 10 untouched stored files: every model's waveform array equal to the re-inferred one;
           (2) all 42 recordings: the window readout of tools/rule4_windows.py (same windows, same grid._prepare +
           periodogram, HAR and L0) on the re-inferred waveforms equal to outputs/rule4/preds_distributed.csv.gz, cell by cell
           (availability and predicted HR). Writes outputs/723/B/i1_rule4_rerun_compare.csv.
  restore  only if compare passed with 0 differences: the 32 replaced files are written back from the re-inferred ones
           (copy; the re-inferred folder is kept). Appends to outputs/723/B/i1_rule4_restore.csv.
"""
import csv
import json
import os
import shutil
import sys
from pathlib import Path

W = Path(__file__).resolve().parents[2]
NEW = W / 'cache' / 'a11' / 'i1_rule4_rerun' / 'waveforms' / 'distributed'
R4 = W / 'cache' / 'rule4' / 'waveforms' / 'distributed' / 'rule4'
CMP = W / 'outputs' / '723' / 'B' / 'i1_rule4_rerun_compare.csv'


def checked_init():
    sys.path.insert(0, str(W / 'tools'))
    import rule4_infer as R  # noqa: E402
    os.environ['OPS2_MCD_CACHE'] = str(NEW)
    R.mcd_infer.CACHE = NEW
    R.init_worker()
    assert str(R.mcd_infer.CACHE) == str(NEW)


def infer():
    import time
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    os.environ['OPS2_RULE4_COND'] = 'distributed'
    sys.path.insert(0, str(W / 'tools'))
    import rule4_infer as R  # noqa: E402
    os.environ['OPS2_MCD_CACHE'] = str(NEW)
    ms = R.models()
    rows = [r for r in R.recordings() if r['probe_dataset'] == 'U']
    assert len(rows) == 42 and len(ms) == 21
    todo = [r for r in rows if not (NEW / 'rule4' / (r['recording_id'] + '.npz')).exists()]
    before = {p.name: p.stat().st_mtime_ns for p in R4.iterdir()}
    started = time.time()
    with ProcessPoolExecutor(max_workers=int(os.environ.get('OPS2_WORKERS', '3')), mp_context=mp.get_context('spawn'),
                             initializer=checked_init) as ex:
        futs = {ex.submit(R.mcd_infer.job, (r, {'rule4': ms})): r for r in todo}
        for n, fut in enumerate(futs, 1):
            m = fut.result()
            print(f"rerun {n}/{len(todo)} {futs[fut]['recording_id']} {m.get('status')} {time.time() - started:.0f}s", flush=True)
    assert {p.name: p.stat().st_mtime_ns for p in R4.iterdir()} == before, 'rule-4 folder changed'


def readout(folder, rid, wins):
    import numpy as np
    sys.path.insert(0, str(W / 'tools'))
    import rule4_windows as RW  # noqa: E402
    z = np.load(folder / f'{rid}.npz')
    info = json.loads(str(z['meta']))
    n, span = int(info['decoded_frames']), float(info['span_seconds'])
    fg = RW.uniform_frame_grid(np.arange(n, dtype=np.float64) * span / (n - 1))
    bounds = {wid: RW.complete_windows(fg, [s])[0] for wid, s in
              wins.drop_duplicates('window_id')[['window_id', 'start_seconds']].itertuples(index=False)}
    out = {}
    for run in [f for f in z.files if f != 'meta']:
        pred = np.asarray(z[run])
        diff = RW.view_of(run) == 'PhysNet'
        for r in wins.itertuples(index=False):
            bd = bounds[r.window_id]
            s = bd['grid_start']
            if not bd['available'] or s + 300 > len(pred):
                out[(run, r.window_id, r.layer)] = (False, np.nan)
                continue
            band = RW.BANDS[r.layer]
            pw = RW.grid._prepare(pred[s:s + 300], diff, band, 'default', 30)
            out[(run, r.window_id, r.layer)] = (True, RW.grid._estimate(pw, 'periodogram', band, 30))
    return out


def compare():
    import numpy as np
    import pandas as pd
    sys.path.insert(0, str(W / 'tools'))
    import rule4_windows as RW  # noqa: E402
    assert not CMP.exists()
    w = pd.read_csv(RW.WINDOWS, usecols=['probe_dataset', 'recording_id', 'subject_id', 'window_id', 'start_seconds', 'layer'])
    w = w[w.probe_dataset.eq('U')]
    stored = pd.read_csv(W / 'outputs' / 'rule4' / 'preds_distributed.csv.gz')
    stored = {(r.run_id, r.window_id, r.layer): (bool(r.available), r.predicted_HR) for r in stored.itertuples()
              if r.window_id.startswith('U|')}
    arr_eq = arr_n = 0
    for p in sorted(R4.glob('subject*.npz')):
        a, b = np.load(p), np.load(NEW / 'rule4' / p.name)
        for k in a.files:
            if k != 'meta':
                arr_n += 1
                arr_eq += bool(np.array_equal(a[k], b[k]))
    cells = diff = avail = 0
    for rid, wins in w.groupby('recording_id'):
        new = readout(NEW / 'rule4', rid, wins)
        for k, (av, hr) in new.items():
            cells += 1
            sa, sh = stored[k]
            same = av == sa and (not av or hr == sh)
            diff += not same
            avail += av
    rows = [dict(check='untouched stored waveforms (10 UBFC files x 21 models) equal to the re-inferred arrays',
                 compared=arr_n, equal=arr_eq),
            dict(check='window readouts (42 UBFC recordings, 21 models, HAR and L0) equal to preds_distributed.csv.gz',
                 compared=cells, equal=cells - diff, available=avail),
            dict(check='stored cells of preds_distributed.csv.gz for UBFC', compared=len(stored), equal='', available='')]
    CMP.parent.mkdir(parents=True, exist_ok=True)
    with open(CMP, 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=['check', 'compared', 'equal', 'available'])
        wr.writeheader()
        wr.writerows(rows)
    for r in rows:
        print(r, flush=True)


def restore():
    rows = list(csv.DictReader(open(CMP, newline='')))
    assert rows[0]['compared'] == rows[0]['equal'] and rows[1]['compared'] == rows[1]['equal'], 'compare not passed'
    assert int(rows[1]['compared']) == int(rows[2]['compared']), 'not every stored cell compared'
    done = []
    for p in sorted((NEW / 'rule4').glob('subject*.npz')):
        dst = R4 / p.name
        if not dst.exists():
            shutil.copy2(p, dst)
            done.append(p.name)
    log = W / 'outputs' / '723' / 'B' / 'i1_rule4_restore.csv'
    with open(log, 'a', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['restored_files', len(done), 'from cache/a11/i1_rule4_rerun (re-inferred, compared equal)'])
    print('restored', len(done), flush=True)


if __name__ == '__main__':
    {'infer': infer, 'compare': compare, 'restore': restore}[sys.argv[1]]()
