"""OPS2 7.23 (A11 item 9d, I-1): inference of the 117 PURE checkpoints of item 9b on the 42 UBFC-rPPG recordings of our copy
of DATASET_2. Outputs only to new folders under cache/a11/i1_infer (7.23b: external code writes only to new directories).

Commands (repro environment):
  main OUT [--arms A --seeds S]   Main analysis (item 9c primary): the VIPL-HR stage (b) path of eval5/vipl.py, imported
        unchanged (decode: HC box of the first frame, larger box 1.5, every frame cropped and resized INTER_AREA 72/128,
        linear interpolation onto the 30-Hz grid of the frame times, DiffNormalized 128 / Raw 160 / Standardized 160;
        b_job: one decode per recording, every model predicted with the RNG reset per recording; inference server and
        allocator-OOM guard of eval5/stage2_predict.py). What this wrapper sets, nothing else:
          - vipl.video_file: the original vid.avi of the recording (read only; no copy);
          - frame times: ground_truth.txt line 3 (s) relative to the first frame; at a repeated frame time (a run of equal
            times) only the first frame is kept, the later frame is skipped by the reader before it is decoded into the
            model input and its PPG sample is dropped (the dedup rule of tools/a11/i1_windows.py and of item 9c);
          - checkpoints: the 117 of cache/a11/i1_v2/checkpoint_index_i1.csv (columns backbone, arm, seed, path, group); the
            manifest rows (kind checkpoint) carry the SHA-256 of each file (public version; the study took them from its
            registered checkpoint manifests); stage2_predict.models_from checks every file's SHA-256 before loading;
            run_id = the run name stored in the checkpoint (checked by the server);
          - FactorizePhys: the default variant (FSAM on), as in the VIPL-HR evaluation.
        Writes OUT/UBFC/pred/<key>/<recording>.npy, recordings.csv, checkpoints.csv, stage2_hashes.txt, run.json.
  rule4 OUT   Sensitivity 2 (item 9c (2)): the rule-4 path (tools/rule4_infer.py -> b1/mcd_infer.job, unchanged; frame units,
        span (frames - 1) / 30) for the 96 checkpoints of the 117 that rule 4 did not evaluate (the other 21 reuse the
        stored rule-4 outputs). mcd_infer.CACHE is set to OUT in every worker after the import and checked; the rule-4 folder
        is checked unchanged at the end. Writes OUT/rule4/<recording>.npz.
"""
import argparse
import contextlib
import csv
import io
import os
import subprocess
import sys
import time
from pathlib import Path

W = Path(__file__).resolve().parents[2]
RAW = Path(__import__('json').loads((W / 'config' / 'paths.json').read_text())['ubfc2_raw'])  # 7.23f: machine path, see config/paths.example.json
INDEX = W / 'cache' / 'a11' / 'i1_v2' / 'checkpoint_index_i1.csv'
R4 = W / 'cache' / 'rule4' / 'waveforms' / 'distributed' / 'rule4'
ROOT = W / 'cache' / 'a11' / 'i1_infer'
VENDOR = str(W / 'vendor' / 'st8_6ebbc9cd')


def new_dir(out):
    out = Path(out).resolve()
    root = ROOT.resolve()   # Path.is_relative_to is Python 3.9+; the repro environment is 3.8
    assert out == root or root in out.parents, f'{out}: outputs only under {ROOT}'
    return out


def frames(rid):
    """Frame times (s, from the first frame) and the kept-frame mask of the dedup rule."""
    import numpy as np
    lines = (RAW / rid / 'ground_truth.txt').read_text().splitlines()
    ts = np.asarray([float(x) for x in lines[2].split()], dtype=np.float64)
    t = ts - ts[0]
    keep = np.concatenate([[True], np.diff(t) > 0])
    assert (np.diff(t[keep]) > 0).all()
    return t, keep


def recordings():
    rids = sorted(os.listdir(RAW), key=lambda x: int(x[7:]))
    assert len(rids) == 42
    return [dict(recording_id=r) for r in rids]


# --------------------------------------------------------------------------------------------- main (VIPL-HR path)
SKIP = None   # in a worker: the decoded-frame indices to skip for the recording being decoded


class SkipCapture:
    """VideoCapture-like reader that skips the given frame indices (the later frames of repeated frame times)."""
    def __init__(self, cap, skip):
        self.cap, self.skip, self.k = cap, set(skip), 0

    def isOpened(self):
        return self.cap.isOpened()

    def read(self):
        while True:
            ok, frame = self.cap.read()
            k, self.k = self.k, self.k + 1
            if not ok or k not in self.skip:
                return ok, frame

    def release(self):
        self.cap.release()


def patch(vipl):
    import numpy as np
    import cv2
    original = cv2.VideoCapture

    @contextlib.contextmanager
    def video_file(rec):
        global SKIP
        t, keep = frames(rec['recording_id'])
        SKIP = [int(i) for i in np.where(~keep)[0]]
        try:
            yield str(RAW / rec['recording_id'] / 'vid.avi')
        finally:
            SKIP = None

    def frame_times(rec, n_frames):
        t, keep = frames(rec['recording_id'])
        if int(keep.sum()) != n_frames:
            return None, f'{n_frames} decoded frames kept, {int(keep.sum())} frame times kept'
        return t[keep], ''

    def capture(p, *a):
        cap = original(p, *a)
        return SkipCapture(cap, SKIP) if SKIP is not None and str(p).startswith(str(RAW)) else cap

    vipl.video_file, vipl.frame_times = video_file, frame_times
    cv2.VideoCapture = capture


def init_worker(vendor):
    sys.path.insert(0, str(W / 'eval5'))
    import vipl
    vipl.init_worker(vendor)
    patch(vipl)


def file_sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def build_index(out):
    """manifest.csv and checkpoint_index.csv (paths, stored run names) in OUT. Public version: the SHA-256 of each checkpoint
    is computed from the file of the index (the study took it from the registered manifests on the remote repository)."""
    sys.path.insert(0, str(W / 'b1'))
    import analyze
    by_path = {r['checkpoint']: r for r in analyze.runs().values()}
    idx = list(csv.DictReader(open(INDEX, newline='')))
    assert len(idx) == 117
    head = None
    man, cix = [], []
    for r in idx:
        sha = file_sha256(r['path'])
        m = by_path.get(r['path'])
        run_id = (m.get('checkpoint_run_id') or m['run_id']) if m else Path(r['path']).parent.name
        man.append(dict(kind='checkpoint', backbone=r['backbone'], arm=r['arm'], seed=r['seed'], n='', sha256=sha))
        cix.append(dict(set='exploratory', backbone=r['backbone'], arm=r['arm'], seed=r['seed'], path=r['path'], run_id=run_id,
                        source=f"A11 item 9b ({r['group']})"))
    assert len({(r['backbone'], r['arm'], r['seed']) for r in man}) == 117
    for name, rows in (('manifest.csv', man), ('checkpoint_index.csv', cix)):
        with open(out / name, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
    return head


def run_main(a):
    import json
    import getpass
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, FIRST_COMPLETED, wait
    sys.path.insert(0, str(W / 'eval5'))
    import vipl
    S2 = vipl.S2
    S2.VENDOR = Path(VENDOR).resolve()
    out = new_dir(a.out) / 'UBFC'
    out.mkdir(parents=True, exist_ok=False)
    head = build_index(out.parent)
    args = argparse.Namespace(checkpoint_index=str(out.parent / 'checkpoint_index.csv'), seeds=a.seeds, arms=a.arms,
                              backbones=None, fsam_off=False, batch1=False, dataset='VIPL', blur=0.0, only_variants=None,
                              set='exploratory')
    manifests = S2.manifest_rows([str(out.parent / 'manifest.csv')])
    models = S2.models_from(args, manifests)
    bad = [m for m in models if m['status'] != 'used']
    assert not bad, f"{len(bad)} checkpoints not usable: {bad[0]['key']} {bad[0]['reason']}"
    log = str(out / 'server.log')
    started = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    probe = S2.Infer(models, a.gpu, log)
    probe_ooms, failed = dict(probe.ooms), probe.failed
    epochs = {x['key']: x['epoch'] for x in probe.loaded}
    probe.close()
    assert not failed, failed
    for m in models:
        m['epoch'] = epochs.get(m['key'], '')
    recs = recordings()
    print('outputs', len(models), 'recordings', len(recs), flush=True)
    rows, ooms = [], {}
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context('spawn'), initializer=init_worker,
                             initargs=(VENDOR,)) as ex:
        todo, inflight = list(recs), {}
        while todo or inflight:
            while todo and len(inflight) < a.workers:
                r = todo.pop(0)
                inflight[ex.submit(vipl.b_job, (r, models, a.gpu, str(out), log))] = r
            fin, _ = wait(list(inflight), return_when=FIRST_COMPLETED)
            for f in fin:
                inflight.pop(f)
                row, sec, oo = f.result()  # a failure stops the run
                rows.append(row)
                for k, n in oo.items():
                    ooms[k] = ooms.get(k, 0) + n
                print(f"ubfc {len(rows)}/{len(recs)} {row['recording_id']} {sec:.0f}s", flush=True)
    for m in models:
        m['allocator_ooms'] = probe_ooms.get(m['key'], 0) + ooms.get(m['key'], 0)
    S2.write_csv(out / 'recordings.csv', sorted(rows, key=lambda r: int(r['recording_id'][7:])))
    S2.write_csv(out / 'checkpoints.csv', [{k: v for k, v in m.items() if k not in ('checkpoint', 'run_id', 'md_inference')}
                                           for m in models])
    lines = [f"{S2.file_sha(p)}  UBFC/{p.relative_to(out).as_posix()}" for p in sorted((out / 'pred').rglob('*.npy'))]
    lines += [f"{S2.file_sha(out / n)}  UBFC/{n}" for n in ('recordings.csv', 'checkpoints.csv')]
    (out / 'stage2_hashes.txt').write_text(''.join(x + '\n' for x in lines))
    run = dict(stage='I-1 main (VIPL-HR stage (b) path on UBFC-rPPG)', started=started, ended=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
               operator=getpass.getuser(), outputs=len(models), recordings=len(rows),
               prediction_files=len(lines) - 2, hash_file_sha256=S2.file_sha(out / 'stage2_hashes.txt'),
               allocator_ooms_total=sum(int(m['allocator_ooms']) for m in models), arms=a.arms, seeds=a.seeds)
    (out / 'run.json').write_text(json.dumps(run, indent=1))
    print('done', json.dumps({k: run[k] for k in ('outputs', 'recordings', 'prediction_files', 'allocator_ooms_total')}),
          flush=True)


# --------------------------------------------------------------------------------------------- rule4 (sensitivity 2)
def models96():
    import rule4_infer as R
    sys.path.insert(0, str(W / 'b1'))
    import analyze
    by_path = {r['checkpoint']: r for r in analyze.runs().values()}
    have = {m['checkpoint'] for m in R.models()}
    idx = [r for r in csv.DictReader(open(INDEX, newline='')) if r['path'] not in have]
    view = {'PhysNet': 'PhysNet', 'RhythmFormer': 'RhythmFormer', 'FactorizePhys-matched': 'FPm'}
    out = []
    for r in idx:
        m = by_path.get(r['path'])
        if m:
            out.append(dict(m))
        else:
            d = Path(r['path']).parent.name
            out.append(dict(run_id=f'ops2_{d}', backbone=r['backbone'], view=view[r['backbone']], strategy=r['arm'],
                            seed=int(r['seed']), checkpoint=r['path'], namespace='ops2', checkpoint_run_id=d))
    assert len(out) == 96 and len({m['run_id'] for m in out}) == 96
    return out


def rule4_init(out):
    sys.path.insert(0, str(W / 'tools'))
    import rule4_infer as R
    os.environ['OPS2_MCD_CACHE'] = str(out)
    R.mcd_infer.CACHE = Path(out)
    R.init_worker()
    assert str(R.mcd_infer.CACHE) == str(out)


def run_rule4(a):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    out = new_dir(a.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ['OPS2_RULE4_COND'] = 'distributed'
    os.environ['OPS2_GPU'] = str(a.gpu)
    sys.path.insert(0, str(W / 'tools'))
    import rule4_infer as R
    os.environ['OPS2_MCD_CACHE'] = str(out)
    R.mcd_infer.CACHE = out
    ms = models96()
    rows = [r for r in R.recordings() if r['probe_dataset'] == 'U']
    assert len(rows) == 42
    todo = [r for r in rows if not (out / 'rule4' / (r['recording_id'] + '.npz')).exists()]
    before = {p.name: p.stat().st_mtime_ns for p in R4.iterdir()}
    started = time.time()
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context('spawn'), initializer=rule4_init,
                             initargs=(str(out),)) as ex:
        futs = {ex.submit(R.mcd_infer.job, (r, {'rule4': ms})): r for r in todo}
        for n, fut in enumerate(futs, 1):
            m = fut.result()
            print(f"rule4 {n}/{len(todo)} {futs[fut]['recording_id']} {m.get('status')} {time.time() - started:.0f}s", flush=True)
    assert {p.name: p.stat().st_mtime_ns for p in R4.iterdir()} == before, 'rule-4 folder changed'
    print('done rule4', len(ms), 'checkpoints', len(rows), 'recordings', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('command', choices=['main', 'rule4'])
    ap.add_argument('out')
    ap.add_argument('--arms'), ap.add_argument('--seeds')
    ap.add_argument('--gpu', default=os.environ.get('OPS2_GPU', '0'))
    ap.add_argument('--workers', type=int, default=3)
    a = ap.parse_args()
    {'main': run_main, 'rule4': run_rule4}[a.command](a)
