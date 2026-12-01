"""OPS2 7.23 5.3 (a): the published rPPG-Toolbox PURE-trained PhysNet weights through our UBFC-rPPG evaluation path, and the
recording-level MAE beside that of our PhysNet (0). No training.

Source: ubicomplab/rPPG-Toolbox, commit b7500b848f84ad7f86e277b4612563b69f4f88f9 (the commit of the main project's
third_party copy), fetched with git (blob filter) into the new empty folder cache/a11/toolbox_b7500b8/repo; only
final_model_release/PURE_PhysNet_DiffNormalized.pth, configs/infer_configs/PURE_UBFC-rPPG_PHYSNET_BASIC.yaml and LICENSE
checked out. No toolbox code is run; the model is the vendored toolbox PhysNet of our inference server.
Commands (repro environment for convert, main for infer and mae):
  convert  torch.load(weights_only=True) of the state dict; the same tensors are wrapped as our inference server reads
           checkpoints (audit/infer_server.py, A4 hash list, unchanged: keys model, epoch, run_id) and saved to
           cache/a11/i1_toolbox/toolbox_PURE_PhysNet.pth (server only). The toolbox configuration asks for the input of our
           PhysNet view (DiffNormalized, chunk 128, HC face box 1.5 on the first frame, no dynamic detection, 72 x 72),
           so nothing else changes.
  infer    the rule-4 inference path (tools/rule4_infer.py: b1/mcd_infer.job on the as-distributed UBFC-rPPG videos,
           span (frames - 1) / 30 s, 30-fps frame units), the 42 UBFC-rPPG recordings only, this one model; waveforms in
           cache/a11/i1_toolbox/waveforms/distributed/rule4/<recording>.npz.
  mae      recording HR of prediction and DiffNormalized contact label with the toolbox calculate_metric_per_video (FFT,
           bandpass 0.75-2.5 Hz; main-project read-only copy, as tools/a11/i1_pipeline_check.py) and the MAE over the 42
           recordings, beside our PhysNet (0) seeds 20261131-33 from the stored rule-4 waveforms; per recording group
           (errors > 3 bpm) the prediction / reference ratio class. Writes outputs/723/B/i1_toolbox_check.csv.
"""
import os
import sys
from pathlib import Path

W = Path(__file__).resolve().parents[2]
SRC = W / 'cache' / 'a11' / 'toolbox_b7500b8' / 'repo' / 'final_model_release' / 'PURE_PhysNet_DiffNormalized.pth'
D = W / 'cache' / 'a11' / 'i1_toolbox'
CKPT = D / 'toolbox_PURE_PhysNet.pth'
RUN_ID = 'rPPG-Toolbox_b7500b8_PURE_PhysNet_DiffNormalized'


def convert():
    import hashlib
    import torch
    assert not CKPT.exists()
    D.mkdir(parents=True, exist_ok=True)
    state = torch.load(SRC, map_location='cpu', weights_only=True)
    torch.save(dict(model=state, epoch=-1, run_id=RUN_ID, model_name='PhysNet', source='rPPG-Toolbox b7500b8 ' + SRC.name), CKPT)
    for p in (SRC, CKPT):
        print(p.name, hashlib.sha256(p.read_bytes()).hexdigest(), flush=True)


def infer():
    os.environ['OPS2_RULE4_COND'] = 'distributed'
    sys.path.insert(0, str(W / 'tools'))
    import rule4_infer as R  # noqa: E402  (sets OPS2_MCD_CACHE to the rule-4 folder at import)
    # 7.23 incident: the first run set the folder before this import, so rule4_infer's import redirected the workers to
    # cache/rule4/waveforms/distributed; the folder is set after the import, and every worker checks it before any job.
    os.environ['OPS2_MCD_CACHE'] = str(D / 'waveforms' / 'distributed')
    import time
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    ms = [dict(run_id=RUN_ID, backbone='PhysNet', view='PhysNet', strategy='(toolbox)', seed=0, five_seed_extra=False,
               checkpoint=str(CKPT), namespace='toolbox')]
    rows = [r for r in R.recordings() if r['probe_dataset'] == 'U']
    assert len(rows) == 42
    cache = D / 'waveforms' / 'distributed' / 'rule4'
    todo = [r for r in rows if not (cache / (r['recording_id'] + '.npz')).exists()]
    started = time.time()
    r4 = W / 'cache' / 'rule4' / 'waveforms' / 'distributed' / 'rule4'
    before = {p.name: p.stat().st_mtime_ns for p in r4.iterdir()}
    with ProcessPoolExecutor(max_workers=int(os.environ.get('OPS2_WORKERS', '3')), mp_context=mp.get_context('spawn'),
                             initializer=checked_init) as ex:
        futs = {ex.submit(R.mcd_infer.job, (r, {'rule4': ms})): r for r in todo}
        for n, fut in enumerate(futs, 1):
            m = fut.result()
            print(f"toolbox {n}/{len(todo)} {futs[fut]['recording_id']} {m.get('status')} {time.time() - started:.0f}s", flush=True)
    assert {p.name: p.stat().st_mtime_ns for p in r4.iterdir()} == before, 'rule-4 folder changed'


def checked_init():
    sys.path.insert(0, str(W / 'tools'))
    import rule4_infer as R  # noqa: E402  (its import points OPS2_MCD_CACHE and mcd_infer.CACHE to the rule-4 folder)
    os.environ['OPS2_MCD_CACHE'] = str(D / 'waveforms' / 'distributed')
    R.mcd_infer.CACHE = D / 'waveforms' / 'distributed'  # the module global job() writes under
    R.init_worker()
    assert str(R.mcd_infer.CACHE) == str(D / 'waveforms' / 'distributed'), R.mcd_infer.CACHE


def mae():
    import csv
    import numpy as np
    V = W / 'vendor' / 'st8_6ebbc9cd'
    sys.path.insert(0, str(V))
    sys.path.insert(0, str(Path(__import__('json').loads((W / 'config' / 'paths.json').read_text())['october_project']) / 'third_party' / 'rPPG-Toolbox'))  # read only (evaluation/post_process.py); 7.23f: machine path, see config/paths.example.json
    os.environ.setdefault('ST9_NAMESPACE', 'st9g')
    from evaluation.post_process import calculate_metric_per_video
    from src.st9g.preprocess import diff_normalize_label
    out = W / 'outputs' / '723' / 'B' / 'i1_toolbox_check.csv'
    assert not out.exists()
    raw = Path(__import__('json').loads((W / 'config' / 'paths.json').read_text())['ubfc2_raw'])  # 7.23f: machine path, see config/paths.example.json
    rids = sorted(os.listdir(raw), key=lambda x: int(x[7:]))
    r4 = W / 'cache' / 'rule4' / 'waveforms' / 'distributed' / 'rule4'
    tb = D / 'waveforms' / 'distributed' / 'rule4'
    rows = []
    for name, folder, key in [('rPPG-Toolbox PURE PhysNet (published weights), our UBFC path', tb, RUN_ID)] + [
            (f'our PhysNet (0) seed {s}', r4, f'st9t_PhysNet_0_{s}') for s in (20261131, 20261132, 20261133)]:
        err, cls = [], {'within 3 bpm': 0, 'ratio ~0.5': 0, 'ratio ~2': 0, 'other': 0}
        for rid in rids:
            p = np.asarray(np.load(folder / f'{rid}.npz', allow_pickle=True)[key], np.float64)
            ppg = np.asarray([float(x) for x in (raw / rid / 'ground_truth.txt').read_text().splitlines()[0].split()])
            hl, hp, _, _ = calculate_metric_per_video(p, diff_normalize_label(ppg)[:len(p)], fs=30, diff_flag=True,
                                                       use_bandpass=True, hr_method='FFT')
            e, q = abs(hp - hl), hp / hl
            err.append(e)
            cls['within 3 bpm' if e <= 3 else 'ratio ~0.5' if abs(q - .5) < .08 else 'ratio ~2' if abs(q - 2) < .15 else 'other'] += 1
        rows.append(dict(model=name, recordings=len(err), recording_MAE_bpm=float(np.mean(err)),
                         recording_error_median_bpm=float(np.median(err)), **{f'recordings_{k}': v for k, v in cls.items()}))
    rows.append(dict(model='rPPG-Toolbox PURE -> UBFC-rPPG PhysNet (published table)', recordings='', recording_MAE_bpm=0.98))
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r, flush=True)


if __name__ == '__main__':
    {'convert': convert, 'infer': infer, 'mae': mae}[sys.argv[1]]()
