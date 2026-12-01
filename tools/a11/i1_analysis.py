"""OPS2 7.23 (A11 items 9c, 9f, 9g, 10; I-1): analysis of the PURE checkpoints on UBFC-rPPG, run only after the SHA-256 of
the prediction files are committed (A11 item 9d; tools/a11/pub723_i1_predsha.py).

Readouts (eval5/stage3_check.read_hr, unchanged: the readout of the VIPL-HR and MCD-rPPG analyses; 300 samples of the
30-Hz grid from the first frame, window j = samples 300 j .. 300 j + 299, float32 as stored, wide band (HAR); PhysNet keys
read as differenced):
  primary   main-pass predictions (cache/a11/i1_infer/main) on the windows of the dedup rule (cache/a11/i1/windows_dedup.csv);
  strict    sensitivity 1: the same predictions on the windows of the strict rule (windows_strict.csv; the recordings without
            repeated frame times, a subset of the primary windows);
  frame_units  sensitivity 2: rule-4-path predictions (the stored rule-4 outputs of the 21 rule-4 checkpoints,
            cache/rule4/waveforms/distributed/rule4, and the new outputs of the other 96, cache/a11/i1_infer/rule4_s2) on the
            windows of 30-fps frame units (windows_frame_units.csv).
Population: verified windows (no signal defect, the three reference estimates agree; primary and strict: no interval
> 200 ms), reference = h_FFT_HAR; high = reference >= 100 bpm, low < 100. Support: windows valid for every one of the 117
checkpoints. Subjects: the UBFC-rPPG subject of each recording.
Statistics (item 10): tools/analysis_704.py m_all (M1-M3 of the test run and the high-HR hit rate, |readout - reference|
<= 3.515625 bpm) with the crossed subject x seed bootstrap of b1/boot.py (B = 10,000, default_rng(20261110)), seeds paired
by index: six seeds (20261131-33, 20261148-50), three (20261131-33) for contrasts with (ii-lag); a contrast uses the windows
valid for every key of both arms (stage3_analyze.pair_windows).
Arms: (0), (i), (ii), (i-pc), (ii-pc), (i-simple) (six seeds), (ii-lag) (three seeds).
Contrasts (item 9f): C1 = (ii-pc)-(0), (i-pc)-(0), (i-simple)-(0) (range augmentation); C2 = (ii-pc)-(ii), C3 = (i-pc)-(i),
(ii-lag)-(ii-pc), (i)-(i-simple) (alignment).
Descriptions (item 9f, fixed texts): premise from the (0) high-HR signed error; range augmentation: high-HR MAE
lowered / raised / not established, low-HR and all-window MAE "no harm of 1 bpm or more" (upper bound < +1) and/or "raised
the error" (interval above 0), otherwise "not established"; alignment: high-HR MAE and hit rate lowered / raised / not
established; the all-arms-below-2-bpm condition per backbone.
Commands (main environment): readouts | analyze [--b 10000] [--workers 4]
Outputs: outputs/723/B/i1_eval/<population>/{counts,arms,contrasts,descriptions}.csv (aggregate); server-only readouts
cache/a11/i1_eval/readouts_<population>.csv.gz.
"""
import os  # noqa: E402
os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
import multiprocessing as mp  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

W = Path(__file__).resolve().parents[2]
VENDOR = str(W / 'vendor' / 'st8_6ebbc9cd')
WIN = W / 'cache' / 'a11' / 'i1'
INF = W / 'cache' / 'a11' / 'i1_infer'
R4 = W / 'cache' / 'rule4' / 'waveforms' / 'distributed' / 'rule4'
SRV = W / 'cache' / 'a11' / 'i1_eval'
OUT = W / 'outputs' / '723' / 'B' / 'i1_eval'
for p in (str(W / 'tools'), str(W / 'eval5'), str(W / 'tools' / 'a11')):
    if p not in sys.path:
        sys.path.insert(0, p)
S6 = [20261131, 20261132, 20261133, 20261148, 20261149, 20261150]
S3_ = [20261131, 20261132, 20261133]
ARMS = ['(0)', '(i)', '(ii)', '(i-pc)', '(ii-pc)', '(i-simple)', '(ii-lag)']
PAIRS = [('C1', '(ii-pc)', '(0)', 'range'), ('(i-pc)-(0)', '(i-pc)', '(0)', 'range'), ('(i-simple)-(0)', '(i-simple)', '(0)', 'range'),
         ('C2', '(ii-pc)', '(ii)', 'alignment'), ('C3', '(i-pc)', '(i)', 'alignment'),
         ('(ii-lag)-(ii-pc)', '(ii-lag)', '(ii-pc)', 'alignment'), ('(i)-(i-simple)', '(i)', '(i-simple)', 'alignment')]
SHORT = {'PhysNet': 'PhysNet', 'RhythmFormer': 'RhythmFormer', 'FactorizePhys-matched': 'FPm', 'FactorizePhys (matched)': 'FPm'}
GRID = 3.515625
A = None


def seeds_of(*arms):
    return S3_ if '(ii-lag)' in arms else S6


# ------------------------------------------------------------------------------------------------ readouts
def keys_main():
    k = pd.read_csv(INF / 'main' / 'UBFC' / 'checkpoints.csv')
    assert len(k) == 117 and k.status.eq('used').all()
    return pd.DataFrame(dict(key=k.key, backbone=k.backbone.map(SHORT), arm=k.arm, seed=k.seed.astype(int),
                             folder=str(INF / 'main' / 'UBFC' / 'pred'), kind='npy'))


def keys_frame_units():
    os.environ.setdefault('OPS2_RULE4_COND', 'distributed')
    import rule4_infer as R
    import i1_infer as I
    rows = []
    for m in R.models():
        rows.append(dict(key=m['run_id'], backbone=SHORT[m['backbone']], arm=m['strategy'], seed=int(m['seed']), folder=str(R4), kind='npz'))
    for m in I.models96():
        b = {'PhysNet': 'PhysNet', 'RhythmFormer': 'RhythmFormer', 'FPm': 'FPm'}[m['view']]
        rows.append(dict(key=m['run_id'], backbone=b, arm=m['strategy'], seed=int(m['seed']), folder=str(INF / 'rule4_s2' / 'rule4'), kind='npz'))
    k = pd.DataFrame(rows)
    assert len(k) == 117 and len(set(zip(k.backbone, k.arm, k.seed))) == 117
    return k


def readout_job(args):
    import stage3_check as SC
    SC.init(VENDOR)
    kind, folder, keys, recs = args   # keys: [(key, diff)], recs: [(rid, [(window_id, j)])]
    out = []
    for rid, wins in recs:
        if kind == 'npy':
            preds = {k: (np.load(Path(folder) / k / (rid + '.npy')) if (Path(folder) / k / (rid + '.npy')).exists() else None) for k, _ in keys}
        else:
            z = np.load(Path(folder) / (rid + '.npz'))
            preds = {k: np.asarray(z[k]) if k in z.files else None for k, _ in keys}
        for k, diff in keys:
            pred = preds[k]
            for wid, j in wins:
                if pred is None or 300 * (j + 1) > len(pred):
                    out.append((k, wid, np.nan, False))
                    continue
                h = SC.read_hr(pred[300 * j:300 * (j + 1)], diff, 'HAR')
                out.append((k, wid, h, bool(np.isfinite(h))))
    return out


def cmd_readouts(workers):
    SRV.mkdir(parents=True, exist_ok=True)
    import stage3_check as SC
    SC.init(VENDOR)
    n = SC.verify_hashes(INF / 'main' / 'UBFC', 'stage2_hashes.txt')
    print('main hash lines verified', n, flush=True)
    for pop, wfile, keys in (('primary', 'windows_dedup.csv', keys_main()), ('strict', 'windows_strict.csv', keys_main()),
                             ('frame_units', 'windows_frame_units.csv', keys_frame_units())):
        dest = SRV / f'readouts_{pop}.csv.gz'
        assert not dest.exists(), dest
        w = pd.read_csv(WIN / wfile)
        recs = [(rid, list(zip(g.window_id, g.window_index.astype(int)))) for rid, g in w.groupby('recording_id')]
        jobs = []
        for (folder, kind), g in keys.groupby(['folder', 'kind']):
            kd = [(r.key, r.backbone == 'PhysNet') for r in g.itertuples()]
            for i in range(0, len(kd), 13):
                jobs.append((kind, folder, kd[i:i + 13], recs))
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as ex:
            rd = pd.DataFrame([x for part in ex.map(readout_job, jobs) for x in part], columns=['key', 'window_id', 'predicted_HR', 'valid'])
        rd = rd.merge(keys[['key', 'backbone', 'arm', 'seed']], on='key')
        rd.to_csv(dest, index=False, compression=dict(method='gzip', mtime=0))
        print(pop, 'readouts', len(rd), 'keys', rd.key.nunique(), 'valid', int(rd.valid.sum()), flush=True)


# ------------------------------------------------------------------------------------------------ analysis
def setup():
    global A
    if A is None:
        import analysis_704 as A_
        A_.setup()
        A = A_


def frame(pop):
    setup()
    w = pd.read_csv(WIN / {'primary': 'windows_dedup.csv', 'strict': 'windows_strict.csv', 'frame_units': 'windows_frame_units.csv'}[pop])
    w = w[w.verified.astype(bool) & np.isfinite(w.h_FFT_HAR)]
    rd = pd.read_csv(SRV / f'readouts_{pop}.csv.gz')
    n_keys = rd.key.nunique()
    assert n_keys == 117
    v = rd[rd.window_id.isin(set(w.window_id))].groupby('window_id').valid.sum()
    support = set(v[v == n_keys].index)
    d = rd.merge(w[['window_id', 'recording_id', 'h_FFT_HAR']], on='window_id')
    d = d[d.window_id.isin(support) & d.valid].copy()
    d['reference_HR'] = d.h_FFT_HAR
    d['set'] = np.where(d.reference_HR >= 100, 'high', 'low')
    d['subject_id'] = d.recording_id.str.replace('subject', '', regex=False)
    d['layer'] = 'HAR'
    return d, w, support


def job_arm(a):
    setup()
    base, g, seeds, b = a
    k = g.key.nunique()
    v = g.groupby(['window_id', 'layer']).key.nunique()
    w = set(v[v == k].index)
    g = g[[x in w for x in zip(g.window_id, g.layer)]]
    pt, ci = A.boot.point_ci(g, seeds, A.m_all, b)
    return A.rows_of(dict(base, windows=len(w), windows_high=int(g[g.set.eq('high')].window_id.nunique()),
                          subjects=g.subject_id.nunique(), subjects_high=g[g.set.eq('high')].subject_id.nunique()), pt, ci, A.keep())


def job_contrast(a):
    setup()
    base, ga, gc, seeds, b = a
    ga, gc, nw = A.S3.pair_windows(ga, gc)
    pt, ci = A.boot.contrast_ci(ga, gc, seeds, A.m_all, b)
    return A.rows_of(dict(base, windows=nw, windows_high=int(ga[ga.set.eq('high')].window_id.nunique()),
                          subjects=ga.subject_id.nunique(), subjects_high=ga[ga.set.eq('high')].subject_id.nunique()), pt, ci, A.keep())


def lrn(lo, hi):
    return 'lowered' if hi < 0 else ('raised' if lo > 0 else 'not established')


def describe(arms, con):
    out = []
    for bb in sorted(arms.backbone.unique()):
        a0 = arms[(arms.backbone == bb) & (arms.arm == '(0)') & (arms.metric == 'signed_error_high')].iloc[0]
        txt = ('read high heart rates low' if a0.ci_hi < -GRID else
               'did not read them low by more than one readout bin' if a0.ci_lo > -GRID else 'not established')
        out.append(dict(backbone=bb, item='premise', contrast='(0)', metric='signed_error_high', description=txt))
        for name, a, c, kind in PAIRS:
            x = con[(con.backbone == bb) & (con.name == name)].set_index('metric')
            if kind == 'range':
                out.append(dict(backbone=bb, item='range augmentation', contrast=name, metric='MAE_high',
                                description={'lowered': 'lowered the high-HR error', 'raised': 'raised it'}.get(
                                    lrn(x.loc['MAE_high', 'ci_lo'], x.loc['MAE_high', 'ci_hi']), 'not established')))
                for m in ('MAE_low', 'MAE_all'):
                    t = []
                    if x.loc[m, 'ci_hi'] < 1:
                        t.append('no harm of 1 bpm or more')
                    if x.loc[m, 'ci_lo'] > 0:
                        t.append('raised the error')
                    out.append(dict(backbone=bb, item='range augmentation', contrast=name, metric=m,
                                    description='; '.join(t) if t else 'not established'))
            else:
                for m in ('MAE_high', 'hit_high'):
                    out.append(dict(backbone=bb, item='alignment', contrast=name, metric=m,
                                    description=lrn(x.loc[m, 'ci_lo'], x.loc[m, 'ci_hi'])))
        mh = arms[(arms.backbone == bb) & (arms.metric == 'MAE_high')]
        out.append(dict(backbone=bb, item='all arms below 2 bpm', contrast='every arm', metric='MAE_high',
                        description=('yes' if (mh.point < 2).all() else 'no') + f' (point estimates; upper bounds below 2: '
                                    f'{int((mh.ci_hi < 2).sum())} of {len(mh)})'))
    return pd.DataFrame(out)


def cmd_analyze(b, workers):
    for pop in ('primary', 'strict', 'frame_units'):
        d, w, support = frame(pop)
        o = OUT / pop
        o.mkdir(parents=True, exist_ok=True)
        assert not (o / 'arms.csv').exists(), o
        wsup = w[w.window_id.isin(support)]
        cnt = []
        for name, m in (('all', np.ones(len(wsup), bool)), ('low (< 100)', wsup.h_FFT_HAR < 100), ('high (>= 100)', wsup.h_FFT_HAR >= 100),
                        ('100-120', (wsup.h_FFT_HAR >= 100) & (wsup.h_FFT_HAR < 120)), ('>= 120', wsup.h_FFT_HAR >= 120)):
            x = wsup[m]
            cnt.append(dict(population=pop, band=name, windows=len(x), subjects=x.recording_id.nunique(), recordings=x.recording_id.nunique()))
        cnt.append(dict(population=pop, band='verified windows before support', windows=len(w), subjects=w.recording_id.nunique(),
                        recordings=w.recording_id.nunique()))
        pd.DataFrame(cnt).to_csv(o / 'counts.csv', index=False)
        aj, cj = [], []
        for bb in ('PhysNet', 'RhythmFormer', 'FPm'):
            db = d[d.backbone.eq(bb)]
            for arm in ARMS:
                s = seeds_of(arm)
                g = db[db.arm.eq(arm) & db.seed.isin(s)]
                assert sorted(g.seed.unique()) == s, (bb, arm)
                aj.append((dict(population=pop, backbone=bb, arm=arm, seeds=len(s)), g, s, b))
            for name, a, c, kind in PAIRS:
                s = seeds_of(a, c)
                cj.append((dict(population=pop, backbone=bb, name=name, contrast=f'{a}-{c}', kind=kind, seeds=len(s)),
                           db[db.arm.eq(a) & db.seed.isin(s)], db[db.arm.eq(c) & db.seed.isin(s)], s, b))
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as ex:
            arms = pd.DataFrame([r for part in ex.map(job_arm, aj) for r in part])
            con = pd.DataFrame([r for part in ex.map(job_contrast, cj) for r in part])
        arms.to_csv(o / 'arms.csv', index=False)
        con.to_csv(o / 'contrasts.csv', index=False)
        describe(arms, con).assign(population=pop).to_csv(o / 'descriptions.csv', index=False)
        print(pop, 'windows in support', len(support), 'arms rows', len(arms), 'contrast rows', len(con), flush=True)
    (OUT / 'run_info.json').write_text(json.dumps(dict(b=b, seeds_six=S6, seeds_three=S3_, grid=GRID), indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('command', choices=['readouts', 'analyze'])
    ap.add_argument('--b', type=int, default=10000)
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    if a.command == 'readouts':
        cmd_readouts(a.workers)
    else:
        cmd_analyze(a.b, a.workers)
