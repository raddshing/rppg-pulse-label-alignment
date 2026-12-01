"""OPS2 7.26b 5 (A12): evaluation of E1 (U-low (i-D), PhysNet and FactorizePhys) and E2 (PURE editing 2x2, FactorizePhys),
run only after the SHA-256 lists of the A12 prediction files are committed. The A11 T-1 evaluation code is reused unchanged
(tools/a11/t1_eval.py frames; tools/a9_eval/a9_e2e3.py VIPL-HR readouts; tools/analysis_704b.py step (b), load, sel, execute;
tools/analysis_704.py job_arm / job_contrast / job_interaction: M1-M3 of the test run and the high-HR hit rate; crossed subject x
seed bootstrap of b1/boot.py, B = 10,000, default_rng(20261110), seeds paired by index). Test sets: MMPD-B (Q*), MCD-rPPG test half
(draft rule), VIPL-HR primary set (HAR). Six seeds 20261131-33 and 20261148-50.

Arms (checkpoints):
  E1 UBFC-rPPG U-low: (i-pc-b1low) (A10 seeds 20261131-33, A11 20261148-50), (i-R-b1low), (i-M-b1low) (A11), (i-D-b1low) (A12).
  E2 PURE first pool, FactorizePhys: (ii-pc) and (ii-lag) = the confirmatory/exploratory first-pool keys of seeds 20261131-33 and
     the A12 first-pool keys '(ii-pc-p1)', '(ii-lag-p1)' of seeds 20261148-50 (the second-pool keys of A6 item 3 with the same
     arm and seeds are not used); (ii-M), (ii-D) (A12, six seeds).
Contrasts (windows with a prediction of every checkpoint of both arms, analysis_704.job_contrast):
  E1: (i-D)-(i-pc), (i-M)-(i-pc), (i-R)-(i-pc), (i-R)-(i-D), (i-R)-(i-M);
  E2: (ii-D)-(ii-pc), (ii-M)-(ii-pc), (ii-lag)-(ii-pc), (ii-lag)-(ii-D), (ii-lag)-(ii-M).
Interactions (windows with a prediction of every checkpoint of the four arms, job_interaction: (a1 - c1) - (a2 - c2)):
  E1: (i-R)-(i-M)-(i-D)+(i-pc) = [(i-R)-(i-M)] - [(i-D)-(i-pc)];  E2: (ii-lag)-(ii-M)-(ii-D)+(ii-pc).
Arms: job_arm (windows with a prediction of every checkpoint of the arm), and per seed the high-HR MAE on the same windows
(mean and sample SD over the six seeds).
Check (command check): the three A11 T-1 contrasts (i-R)-(i-pc), (i-M)-(i-pc), (i-R)-(i-M) of PhysNet and FactorizePhys are
recomputed on the frames of this evaluation and compared with the stored rows (results/a11/t1/t1_contrasts.csv, Table III
bottom): every metric's point and interval must be equal.
Commands (main environment): vipl_readouts GROUP | test_check GROUP | check GROUP [--b] | analyze GROUP [--b]
  GROUP: A12_PhysNet, A12_FPm (inference folders cache/infer726b/<GROUP>/{MMPD_B, MCD_test, vipl_main}).
Outputs: outputs/726b/eval/<GROUP>/{arms,arm_seeds,contrasts,interactions,table3_check}.csv; server-only readouts and step (b)
outputs in cache/a12/eval/<GROUP>/.
"""
import argparse
import io
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'a11'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'a9_eval'))
import t1_eval as T1  # noqa: E402  (imported first: keeps analysis_704b's default stage-2 folders)
import a9_e2e3 as E  # noqa: E402
from a9_e2e3 import A, AB, C, np, pd, W  # noqa: E402

I726 = W / 'cache' / 'infer726b'
SRV = W / 'cache' / 'a12' / 'eval'
OUT = W / 'outputs' / '726b' / 'eval'
GROUPS = ('A12_PhysNet', 'A12_FPm')
T1G = {'A12_PhysNet': 'T1_PhysNet', 'A12_FPm': 'T1_FPm'}
BB = {'A12_PhysNet': 'PhysNet', 'A12_FPm': 'FactorizePhys (matched)'}
S6 = [20261131, 20261132, 20261133, 20261148, 20261149, 20261150]
S3, SN = S6[:3], S6[3:]
NAMES = {'MMPD': 'MMPD-B', 'MCD': 'MCD-rPPG test', 'VIPL': 'VIPL-HR'}
UR, UM, UP, UD = '(i-R-b1low)', '(i-M-b1low)', '(i-pc-b1low)', '(i-D-b1low)'
PC, LAG, M, D = '(ii-pc)', '(ii-lag)', '(ii-M)', '(ii-D)'
E1_ARMS = [UP, UR, UM, UD]
E1_PAIRS = [('(i-D)-(i-pc)', UD, UP), ('(i-M)-(i-pc)', UM, UP), ('(i-R)-(i-pc)', UR, UP), ('(i-R)-(i-D)', UR, UD), ('(i-R)-(i-M)', UR, UM)]
E1_INTER = ('(i-R)-(i-M)-(i-D)+(i-pc)', (UR, UM, UD, UP))
E2_ARMS = [PC, LAG, M, D]
E2_PAIRS = [('(ii-D)-(ii-pc)', D, PC), ('(ii-M)-(ii-pc)', M, PC), ('(ii-lag)-(ii-pc)', LAG, PC), ('(ii-lag)-(ii-D)', LAG, D), ('(ii-lag)-(ii-M)', LAG, M)]
E2_INTER = ('(ii-lag)-(ii-M)-(ii-D)+(ii-pc)', (LAG, M, D, PC))
T3 = [('(i-R)-(i-pc) UBFC', UR, UP), ('(i-M)-(i-pc) UBFC', UM, UP), ('(i-R)-(i-M) UBFC', UR, UM)]


def folders_for(g, with_a12=True):
    t1 = T1.folders_for(T1G[g])

    def f(part, ds):
        pas = {'MMPD': 'MMPD_B', 'MCD': 'MCD_test'}[ds]
        return t1(part, ds) + ([I726 / g / pas] if with_a12 else [])
    return f


def cmd_test_check(g, workers):
    AB.CHECK = SRV / g / 'test_check'
    AB.stage2_folders = folders_for(g)
    AB.cmd_check('test', workers)


def frames(g, with_a12=True):
    """t1_eval.frames of the T-1 group, plus the A12 readouts (VIPL-HR) and folders (step (b) of the test sets)."""
    old, _, _, _ = C.vipl_frame()
    parts = [old]
    rdirs = [E.CACHE / 'vipl', E.CACHE / T1.B1[T1G[g]] / 'vipl', T1.SRV / T1G[g] / 'vipl'] + ([SRV / g / 'vipl'] if with_a12 else [])
    for rdir in rdirs:
        d, _ = E.vipl_new_frame(rdir)
        parts.append(d)
    vipl = pd.concat(parts, ignore_index=True)
    out = {'VIPL': C.SA.restrict(vipl.pipe(C.primary)).drop_duplicates(['key', 'window_id', 'layer'])}
    AB.CHECK = (SRV / g if with_a12 else T1.SRV / T1G[g]) / 'test_check'
    AB.stage2_folders = folders_for(g, with_a12)
    for ds in ('MMPD', 'MCD'):
        out[ds] = AB.load('test', ds)[0]
    return out


def e2_arms(f, bb):
    """(ii-pc) and (ii-lag) of six seeds: seeds 20261131-33 of the first-pool keys, 20261148-50 of the A12 '-p1' keys."""
    f = f[f.backbone.eq(bb)]
    x = f[f.strategy.isin([M, D])]
    old = f[f.strategy.isin([PC, LAG]) & f.seed.isin(S3)]
    new = f[f.strategy.isin(['(ii-pc-p1)', '(ii-lag-p1)']) & f.seed.isin(SN)].copy()
    new['strategy'] = new.strategy.replace({'(ii-pc-p1)': PC, '(ii-lag-p1)': LAG})
    return pd.concat([x, old, new], ignore_index=True)


def pub(path):
    r = subprocess.run(['git', '-C', str(W / 'cache' / 'public_main'), 'show', f'public-main:{path}'], capture_output=True, check=True,
                       env={'GIT_OPTIONAL_LOCKS': '0', 'PATH': '/usr/bin:/bin'})
    return pd.read_csv(io.BytesIO(r.stdout))


def t3_jobs(fr, bb, b):
    jobs = []
    for ds, f in fr.items():
        for name, a, c in T3:
            ga, gc = AB.sel(f, bb, a, S6), AB.sel(f, bb, c, S6)
            jobs.append(('contrast', S6, (dict(dataset=NAMES[ds], experiment='T1', backbone=bb, corpus='UBFC-rPPG', name=name,
                                                contrast=f'{a}-{c}', seeds=6), ga, gc, b)))
    return jobs


def compare_t3(res):
    st = pub('results/a11/t1/t1_contrasts.csv')
    st = st[st.name.isin([n for n, _, _ in T3])]
    new = pd.DataFrame(res)
    m = st.merge(new, on=['dataset', 'backbone', 'name', 'metric'], suffixes=('_stored', '_new'))
    out = []
    for r in m.itertuples():
        eq = all((np.isnan(getattr(r, f'{k}_stored')) and np.isnan(getattr(r, f'{k}_new'))) or
                 abs(getattr(r, f'{k}_stored') - getattr(r, f'{k}_new')) <= 1e-9 for k in ('point', 'ci_lo', 'ci_hi'))
        out.append(dict(dataset=r.dataset, backbone=r.backbone, name=r.name, metric=r.metric, windows_stored=r.windows_stored,
                        windows_new=r.windows_new, point_stored=r.point_stored, point_new=r.point_new, ci_lo_stored=r.ci_lo_stored,
                        ci_lo_new=r.ci_lo_new, ci_hi_stored=r.ci_hi_stored, ci_hi_new=r.ci_hi_new,
                        equal=bool(eq and r.windows_stored == r.windows_new)))
    return pd.DataFrame(out)


def cmd_check(g, workers, b, with_a12):
    """Table III (bottom) rows recomputed on the frames of this evaluation (with_a12: the full A12 frames; otherwise T-1 only)."""
    A.setup()
    out = OUT / g / ('table3_check.csv' if with_a12 else 'table3_check_t1_frames.csv')
    if out.exists():
        sys.exit(f'{out} exists; move it aside first')
    fr = frames(g, with_a12)
    res = AB.execute(t3_jobs(fr, BB[g], b), workers, f'a12 check {g}')
    cmp_ = compare_t3(res['contrast'])
    out.parent.mkdir(parents=True, exist_ok=True)
    cmp_.to_csv(out, index=False)
    print('table III rows compared', len(cmp_), 'equal', int(cmp_.equal.sum()), flush=True)
    return cmp_


def cmd_analyze(g, workers, b):
    A.setup()
    t0 = time.time()
    out = OUT / g
    for n in ('arms.csv', 'arm_seeds.csv', 'contrasts.csv', 'interactions.csv'):
        if (out / n).exists():
            sys.exit(f'{out / n} exists; move it aside first')
    fr = frames(g)
    bb = BB[g]
    jobs, seeds_rows = [], []
    experiments = [('E1', 'UBFC-rPPG', E1_ARMS, E1_PAIRS, E1_INTER, lambda f: f)]
    if bb == 'FactorizePhys (matched)':
        experiments.append(('E2', 'PURE', E2_ARMS, E2_PAIRS, E2_INTER, lambda f: e2_arms(f, bb)))
    for ds, f0 in fr.items():
        for exp, corpus, arms, pairs, inter, prep in experiments:
            f = prep(f0)
            base = dict(dataset=NAMES[ds], experiment=exp, backbone=bb, corpus=corpus, seeds=6)
            for arm in arms:
                gg = AB.sel(f, bb, arm, S6)
                assert gg is not None, (ds, exp, arm)
                assert gg.groupby('seed').key.nunique().eq(1).all(), (ds, exp, arm, 'one key per seed')
                jobs.append(('arm', S6, (dict(base, arm=arm), gg, b)))
                w, nw = C.arm_windows(gg, S6)
                for sd in S6:
                    x = w[w.seed.eq(sd)]
                    e = (x.predicted_HR - x.reference_HR).abs()
                    seeds_rows.append(dict(base, arm=arm, seed=sd, windows=nw, MAE_high=float(e[x.set.eq('high')].mean()),
                                           MAE_low=float(e[x.set.eq('low')].mean()), MAE_all=float(e.mean())))
            for name, a, c in pairs:
                jobs.append(('contrast', S6, (dict(base, name=name, contrast=f'{a}-{c}'), AB.sel(f, bb, a, S6), AB.sel(f, bb, c, S6), b)))
            name, parts = inter
            jobs.append(('interaction', S6, (dict(base, name=name, arms=' | '.join(parts)), [AB.sel(f, bb, x, S6) for x in parts], b)))
    jobs += t3_jobs(fr, bb, b)
    print('jobs', len(jobs), round(time.time() - t0), flush=True)
    res = AB.execute(jobs, workers, f'a12 {g}')
    out.mkdir(parents=True, exist_ok=True)
    con = pd.DataFrame(res['contrast'])
    t3 = con[con.experiment.eq('T1')]
    pd.DataFrame(res['arm']).to_csv(out / 'arms.csv', index=False)
    con[~con.experiment.eq('T1')].to_csv(out / 'contrasts.csv', index=False)
    pd.DataFrame(res['interaction']).to_csv(out / 'interactions.csv', index=False)
    s = pd.DataFrame(seeds_rows)
    s.to_csv(out / 'arm_seeds.csv', index=False)
    cmp_ = compare_t3(t3.to_dict('records'))
    cmp_.to_csv(out / 'table3_check.csv', index=False)
    info = dict(group=g, seconds=time.time() - t0, jobs=len(jobs), b=b, table3_rows=len(cmp_), table3_equal=int(cmp_.equal.sum()))
    (out / 'run_info.json').write_text(json.dumps(info, indent=1, default=str))
    print(json.dumps(info, default=str), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['vipl_readouts', 'test_check', 'check', 'analyze'])
    ap.add_argument('group', choices=GROUPS)
    ap.add_argument('--workers', type=int, default=4), ap.add_argument('--b', type=int, default=10000)
    ap.add_argument('--t1-frames', action='store_true', help='check: frames of T-1 only (before the A12 inference)')
    a = ap.parse_args()
    if a.cmd == 'vipl_readouts':
        E.cmd_vipl_readouts(a.workers, I726 / a.group / 'vipl_main', SRV / a.group / 'vipl')
    elif a.cmd == 'test_check':
        cmd_test_check(a.group, a.workers)
    elif a.cmd == 'check':
        cmd_check(a.group, a.workers, a.b, not a.t1_frames)
    else:
        cmd_analyze(a.group, a.workers, a.b)


if __name__ == '__main__':
    main()
