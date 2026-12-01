"""OPS2 7.24 A1, A4-A7 (sixth internal review; stored predictions only, no training, no inference): T-1 re-analysis.
Definitions in docs/REVIEW6_ANALYSES.txt (written before these values were computed). The T-1 evaluation code is imported
unchanged (tools/a11/t1_eval.py: frames, seeds, arm names; tools/analysis_704.py: m_all, job_contrast; b1/boot.py: crossed
subject x seed bootstrap, B = 10,000, default_rng(20261110); stage3_analyze.pair_windows; tools/a9_8/a9_8f.py: subject_rows,
m_sw), and the output folder is new (outputs/724/A/<command>/<GROUP>/).

Commands (main environment), per group T1_PhysNet | T1_FPm | T1_RhythmFormer:
  a1     band metrics: per contrast of A1 and test set, the high-HR windows of the paired windows split into 100-120 and
         >= 120 bpm; MAE, hit rate, signed error, Spearman of a - c with intervals and the arm values beside them; window
         and subject counts per band.
  a45    job_contrast (all metrics) for B1 (i)-(i-pc) (A4) and the A5 contrasts (i-R)-(0), (i-M)-(0) on U-low and
         (ii-lag)-(0) on PURE, seeds 20261131-33.
  a6     subject-equal MAE (high, low, all) and hit rate (high) for (i-R)-(i-pc) and (i-R)-(i-M); and the replicate vectors
         of the window-weighted (i-R)-(i-pc) high-HR MAE and hit rate (PhysNet, FactorizePhys) for the C5 p and Holm.
  a7     the selection of t1_eval.cmd_phase without the waveforms: pairs, windows, subjects of the windows used and of the
         band.
  summary  A4 table, A6 Holm, A7 table over the three groups (outputs/724/A/summary/).
Options: --workers N, --b B (default 10,000).
"""
import argparse
import json
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'a11'))
import t1_eval as T  # noqa: E402
from t1_eval import A, AB, np, pd, W  # noqa: E402

OUT = W / 'outputs' / '724' / 'A'
S3_ = T.S3_
UR, UM, UP, PI, PP, PM = T.UR, T.UM, T.UP, T.PI, T.PP, T.PM
B1I, B10 = '(i-b1low)', '(0-b1low)'
BANDS = [('100-120', 100.0, 120.0), ('>=120', 120.0, np.inf)]
# name, corpus, a, c, seed rule ('t1': t1_eval.seeds_for; 's3': 20261131-33)
A1_PAIRS = [('(i-R)-(i-pc) UBFC', 'UBFC-rPPG', UR, UP, 't1'), ('(i-M)-(i-pc) UBFC', 'UBFC-rPPG', UM, UP, 't1'),
            ('(i-R)-(i-M) UBFC', 'UBFC-rPPG', UR, UM, 't1'), ('B1 (i)-(i-pc) UBFC', 'UBFC-rPPG', B1I, UP, 's3'),
            ('(i)-(i-pc) PURE', 'PURE', PI, PP, 'rf3'), ('(i-M)-(i-pc) PURE', 'PURE', PM, PP, 't1')]
A45_PAIRS = [('A4', 'B1 (i)-(i-pc) UBFC', 'UBFC-rPPG', B1I, UP), ('A5', '(i-R)-(0) UBFC', 'UBFC-rPPG', UR, B10),
             ('A5', '(i-M)-(0) UBFC', 'UBFC-rPPG', UM, B10), ('A5', '(ii-lag)-(0) PURE', 'PURE', '(ii-lag)', '(0)')]
A6_PAIRS = [('(i-R)-(i-pc) UBFC', UR, UP), ('(i-R)-(i-M) UBFC', UR, UM)]


def seeds(rule, bb, arms):
    if rule == 's3':
        return S3_
    if rule == 'rf3':   # 7.23f registered reading: RhythmFormer PURE-side contrasts on three seeds
        return S3_ if bb == 'RhythmFormer' else T.seeds_for(bb, arms)
    return T.seeds_for(bb, arms)


# ------------------------------------------------------------------ metrics (worker side)
def m_band(Wt, r, p, s):
    """MAE, hit rate, signed error and Spearman over the windows marked 'b' (the band); Spearman as boot.m2 (guards)."""
    boot = A.boot
    m = s == 'b'
    R = len(Wt)
    if not m.any():
        return {k: np.full(R, np.nan) for k in ('MAE', 'hit', 'signed_error', 'spearman')}
    Wm, rr, pp = Wt[:, m], r[m], p[m]
    out = dict(MAE=boot.mae(Wm, rr, pp), hit=boot._wmean(Wm, (np.abs(pp - rr) <= A.GRID + 1e-6).astype(float)),
               signed_error=boot.bias(Wm, rr, pp), spearman=boot.spearman(Wm, rr, pp))
    bad = (Wm.sum(1) < 3) | ~(boot._wcov(Wm, rr, rr) > 1e-12) | ~(boot._wcov(Wm, pp, pp) > 1e-12)
    out['spearman'] = np.where(bad, np.nan, out['spearman'])
    return out


def mark(g, lo, hi):
    inb = g.set.eq('high') & (g.reference_HR >= lo) & (g.reference_HR < hi)
    return g.assign(set=np.where(inb, 'b', 'x'))


def rows_of(base, pt, ci, keys):
    return [dict(base, metric=k, point=pt.get(k, np.nan), ci_lo=ci.get(k, (np.nan, np.nan))[0],
                 ci_hi=ci.get(k, (np.nan, np.nan))[1]) for k in keys]


def job_a1(a):
    base, ga, gc, sd, b = a
    boot = A.boot
    ga, gc, nw = A.S3.pair_windows(ga, gc)
    out = []
    for band, lo, hi in BANDS:
        xa, xc = mark(ga, lo, hi), mark(gc, lo, hi)
        one = xa[xa.seed.eq(sd[0]) & xa.set.eq('b')]
        cnt = dict(band=band, paired_windows=nw, windows=int(one.window_id.nunique()), subjects=int(one.subject_id.nunique()))
        pt, ci = boot.contrast_ci(xa, xc, sd, m_band, b)
        out += rows_of(dict(base, **cnt, kind='a - c'), pt, ci, ['MAE', 'hit', 'signed_error', 'spearman'])
        for which, x in (('a', xa), ('c', xc)):
            pt, ci = boot.point_ci(x, sd, m_band, b)
            out += rows_of(dict(base, **cnt, kind=which), pt, ci, ['MAE', 'hit', 'signed_error', 'spearman'])
    # check (point only): the two bands together, i.e. every high-HR window, against analysis_704.m_all on the same windows
    xa, xc = mark(ga, 100.0, np.inf), mark(gc, 100.0, np.inf)
    pb, _ = boot.contrast_ci(xa, xc, sd, m_band, 0)
    pm, _ = boot.contrast_ci(ga, gc, sd, A.m_all, 0)
    out.append(dict(base, band='check: >=100 vs m_all', paired_windows=nw, kind='a - c', metric='check',
                    point=float(all(np.isclose(pb[k], pm[j], rtol=0, atol=1e-12) or (np.isnan(pb[k]) and np.isnan(pm[j]))
                                    for k, j in (('MAE', 'MAE_high'), ('hit', 'hit_high'), ('signed_error', 'signed_error_high'),
                                                 ('spearman', 'spearman_high'))))))
    return out


def job_a45(a):
    base, ga, gc, sd, b = a
    A.SEEDS = list(sd)
    return A.job_contrast((base, ga, gc, b))


def m_hit_subject(Wt, r, p, s):
    return {'SW_hit_high': A.boot._wmean(Wt[:, s == 'high'], p[s == 'high']) if (s == 'high').any() else np.full(len(Wt), np.nan)}


def subject_hit_rows(g):
    """Per seed and subject: share of the subject's high-HR windows read within 3.515625 bpm (value in predicted_HR)."""
    e = g[g.set.eq('high')].assign(h=((g.predicted_HR - g.reference_HR).abs() <= A.GRID + 1e-6).astype(float))
    a = e.groupby(['seed', 'subject_id']).agg(predicted_HR=('h', 'mean'), windows=('h', 'size')).reset_index()
    return a.assign(set='high', reference_HR=0.0, window_id=a.subject_id + '|high')


def job_a6(a):
    import a9_8f as F
    base, ga, gc, sd, b = a
    boot = A.boot
    ga, gc, nw = A.S3.pair_windows(ga, gc)
    sa, sc = F.subject_rows(ga), F.subject_rows(gc)
    pt, ci = boot.contrast_ci(sa, sc, sd, F.m_sw, b)
    out = []
    for k in pt:
        n = k.rsplit('_', 1)[1]
        out.append(dict(base, windows=nw, subjects=int(sa[sa.seed.eq(sd[0]) & sa.set.eq(n)].subject_id.nunique()), metric=k,
                        point=pt[k], ci_lo=ci[k][0], ci_hi=ci[k][1]))
    ha, hc = subject_hit_rows(ga), subject_hit_rows(gc)
    pt, ci = boot.contrast_ci(ha, hc, sd, m_hit_subject, b)
    out.append(dict(base, windows=nw, subjects=int(ha[ha.seed.eq(sd[0])].subject_id.nunique()), metric='SW_hit_high',
                    point=pt['SW_hit_high'], ci_lo=ci['SW_hit_high'][0], ci_hi=ci['SW_hit_high'][1]))
    ptw, ciw = boot.contrast_ci(ga, gc, sd, A.m_all, b)
    for k in ('MAE_high', 'MAE_low', 'MAE_all', 'hit_high'):
        out.append(dict(base, windows=nw, subjects=int(ga.subject_id.nunique()), metric=f'window-weighted {k} (check value)',
                        point=ptw[k], ci_lo=ciw[k][0], ci_hi=ciw[k][1]))
    return out


def job_reps(a):
    """Replicate vectors of a - c for MAE_high and hit_high (c5_holm.reps_contrast with the two metrics)."""
    base, ga, gc, sd, b = a
    boot = A.boot
    ga, gc, nw = A.S3.pair_windows(ga, gc)
    subjects = boot.numeric_subject_order(set(ga.subject_id) | set(gc.subject_id))
    sa, sb = boot.Sample(ga, subjects, sd), boot.Sample(gc, subjects, sd)
    keys = ('MAE_high', 'hit_high')

    def f(Wt):
        va, vb = boot.per_seed(sa, A.m_all, Wt), boot.per_seed(sb, A.m_all, Wt)
        return {s: {k: va[s][k] - vb[s][k] for k in keys} for s in sd}
    full = f(np.ones((1, len(subjects))))
    point = {k: float(np.nanmean([full[s][k][0] for s in sd])) for k in keys}
    isub, iseed = boot.draws(len(subjects), len(sd), b)
    reps = {k: np.empty(b) for k in keys}
    for c in range(0, b, 500):
        Wsub = boot.subject_weights(isub[c:c + 500], len(subjects))
        vals = f(Wsub)
        for k in keys:
            stack = np.stack([vals[s][k] for s in sd])
            chosen = stack[iseed[c:c + 500].T, np.arange(Wsub.shape[0])[None, :]]
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                reps[k][c:c + 500] = np.nanmean(chosen, axis=0)
    out = []
    for k in keys:
        v = reps[k][np.isfinite(reps[k])]
        p = min(1.0, 2 * min(float(np.mean(v <= 0)), float(np.mean(v >= 0))))
        out.append(dict(base, windows=nw, subjects=len(subjects), metric=k, point=point[k],
                        ci_lo=float(np.nanpercentile(reps[k], 2.5)), ci_hi=float(np.nanpercentile(reps[k], 97.5)),
                        replicates_finite=int(len(v)), p_two_sided=p))
    return out


def run(a):
    kind, payload = a
    return kind, globals()[f'job_{kind}'](payload)


def init():
    A.setup()
    sys.path.insert(0, str(W / 'tools' / 'a9_8'))


def execute(jobs, workers, label):
    res, t0 = {}, time.time()
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn'), initializer=init) as ex:
        for n, (kind, rows) in enumerate(ex.map(run, jobs), 1):
            res.setdefault(kind, []).extend(rows)
            print(f'{label} job {n}/{len(jobs)} {time.time() - t0:.0f}s', flush=True)
    return res


def newdir(*parts):
    d = OUT.joinpath(*parts)
    if d.exists():
        sys.exit(f'{d} exists; move it aside first')
    return d


# ------------------------------------------------------------------ commands
def cmd_a1(g, workers, b):
    out = newdir('a1', g)
    A.setup()
    fr, bb, jobs = T.frames(g), T.BB[g], []
    for ds, f in fr.items():
        for name, corpus, a, c, rule in A1_PAIRS:
            sd = seeds(rule, bb, [a, c])
            ga, gc = AB.sel(f, bb, a, sd), AB.sel(f, bb, c, sd)
            assert ga is not None and gc is not None, (ds, name)
            jobs.append(('a1', (dict(dataset=T.NAMES[ds], backbone=bb, corpus=corpus, name=name, contrast=f'{a}-{c}',
                                     seeds=len(sd)), ga, gc, sd, b)))
    res = execute(jobs, workers, f'a1 {g}')
    out.mkdir(parents=True)
    pd.DataFrame(res['a1']).to_csv(out / 'a1_band_metrics.csv', index=False)


def cmd_a45(g, workers, b):
    out = newdir('a45', g)
    A.setup()
    fr, bb, jobs = T.frames(g), T.BB[g], []
    for ds, f in fr.items():
        for item, name, corpus, a, c in A45_PAIRS:
            ga, gc = AB.sel(f, bb, a, S3_), AB.sel(f, bb, c, S3_)
            if ga is None or gc is None:
                continue   # B1 arms exist for each group's own backbone only
            jobs.append(('a45', (dict(item=item, dataset=T.NAMES[ds], experiment='T1', backbone=bb, corpus=corpus, name=name,
                                      contrast=f'{a}-{c}', seeds=3), ga, gc, S3_, b)))
    res = execute(jobs, workers, f'a45 {g}')
    out.mkdir(parents=True)
    pd.DataFrame(res['a45']).to_csv(out / 'a45_contrasts.csv', index=False)


def cmd_a6(g, workers, b):
    out = newdir('a6', g)
    A.setup()
    fr, bb, jobs = T.frames(g), T.BB[g], []
    for ds, f in fr.items():
        for name, a, c in A6_PAIRS:
            sd = T.seeds_for(bb, [a, c])
            ga, gc = AB.sel(f, bb, a, sd), AB.sel(f, bb, c, sd)
            base = dict(dataset=T.NAMES[ds], backbone=bb, name=name, contrast=f'{a}-{c}', seeds=len(sd))
            jobs.append(('a6', (base, ga, gc, sd, b)))
            if name.startswith('(i-R)-(i-pc)') and bb != 'RhythmFormer':
                jobs.append(('reps', (base, ga, gc, sd, b)))
    res = execute(jobs, workers, f'a6 {g}')
    out.mkdir(parents=True)
    pd.DataFrame(res['a6']).to_csv(out / 'a6_subject_equal.csv', index=False)
    if 'reps' in res:
        pd.DataFrame(res['reps']).to_csv(out / 'a6_reps_p.csv', index=False)


def cmd_a7(g):
    out = newdir('a7', g)
    A.setup()
    fr, bb, rows = T.frames(g), T.BB[g], []
    for ds, f in fr.items():
        f = f[f.backbone.eq(bb) & f.layer.eq('HAR')]
        for name, corpus, a, c, kind in T.PHASE_PAIRS:
            for rule in ('t1', 'rf3') if bb == 'RhythmFormer' and name == '(i)-(i-pc) PURE' else ('t1',):
                sd = seeds(rule, bb, [a, c])
                ga, gc = AB.sel(f, bb, a, sd), AB.sel(f, bb, c, sd)
                m = ga.merge(gc, on=['window_id', 'seed'], suffixes=('_a', '_c'))
                m = m[(m.reference_HR_a >= 100) & (m.reference_HR_a < 140)]
                used = m[((m.predicted_HR_a - m.reference_HR_a).abs() <= A.GRID + 1e-6) &
                         ((m.predicted_HR_c - m.reference_HR_a).abs() <= A.GRID + 1e-6)]
                for band, lo, hi in T.BANDS7E:
                    x = used[(used.reference_HR_a >= lo) & (used.reference_HR_a < hi)]
                    y = m[(m.reference_HR_a >= lo) & (m.reference_HR_a < hi)]
                    rows.append(dict(dataset=T.NAMES[ds], backbone=bb, contrast=name, seeds=len(sd), band=band, pairs=len(x),
                                     windows=x.window_id.nunique(), subjects_used=x.subject_id_a.nunique(),
                                     band_windows=y.window_id.nunique(), band_subjects=y.subject_id_a.nunique(),
                                     band_pairs=len(y), share_windows_used=x.window_id.nunique() / y.window_id.nunique() if len(y) else np.nan,
                                     share_pairs_used=len(x) / len(y) if len(y) else np.nan))
    out.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(out / 'a7_phase_sample.csv', index=False)


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p, kind='stable')
    adj, run_max, n = np.empty(len(p)), 0.0, len(p)
    for j, i in enumerate(o):
        run_max = max(run_max, min(1.0, (n - j) * p[i]))
        adj[i] = run_max
    rank = np.empty(len(p), int)
    rank[o] = np.arange(1, n + 1)
    return adj, rank


def cmd_summary():
    out = newdir('summary')
    t1 = W / 'outputs' / '723' / 'A' / 't1_eval'
    con = pd.concat([pd.read_csv(t1 / g / 'contrasts.csv') for g in T.GROUPS], ignore_index=True)
    a45 = pd.concat([pd.read_csv(OUT / 'a45' / g / 'a45_contrasts.csv') for g in T.GROUPS], ignore_index=True)
    # A4
    mets = ['MAE_high', 'hit_high', 'spearman_high', 'signed_error_low', 'MAE_all']
    b1 = a45[a45.item.eq('A4')].assign(condition='B1 (i)-(i-pc)')
    t = con[con.name.isin(['(i-M)-(i-pc) UBFC', '(i-R)-(i-pc) UBFC'])].copy()
    t['condition'] = t.name.str.replace(' UBFC', '', regex=False)
    keep = ['condition', 'backbone', 'dataset', 'seeds', 'windows', 'subjects', 'metric', 'point', 'ci_lo', 'ci_hi']
    a4 = pd.concat([b1[keep], t[keep]], ignore_index=True)
    a4 = a4[a4.metric.isin(mets)].reset_index(drop=True)
    a4['interval'] = np.where(a4.ci_lo > 0, 'above 0', np.where(a4.ci_hi < 0, 'below 0', 'includes 0'))
    cnt = a4.groupby(['condition', 'metric']).agg(cells=('point', 'size'), above_0=('ci_lo', lambda x: int((x > 0).sum())),
                                                  below_0=('ci_hi', lambda x: int((x < 0).sum()))).reset_index()
    out.mkdir(parents=True)
    a4.to_csv(out / 'a4_conditions.csv', index=False)
    cnt.to_csv(out / 'a4_counts.csv', index=False)
    # A6 Holm
    reps = pd.concat([pd.read_csv(OUT / 'a6' / g / 'a6_reps_p.csv') for g in ('T1_PhysNet', 'T1_FPm')], ignore_index=True)
    st = con[con.name.eq('(i-R)-(i-pc) UBFC')].set_index(['dataset', 'backbone', 'metric'])
    hrows = []
    for m, x in reps.groupby('metric'):
        x = x.copy()
        s = st.loc[[(d, bb, m) for d, bb in zip(x.dataset, x.backbone)]]
        x['stored_point'], x['stored_ci_lo'], x['stored_ci_hi'] = s.point.to_numpy(), s.ci_lo.to_numpy(), s.ci_hi.to_numpy()
        x['equals_stored'] = ((x.point == x.stored_point) & (x.ci_lo == x.stored_ci_lo) & (x.ci_hi == x.stored_ci_hi)
                              & (x.windows.to_numpy() == s.windows.to_numpy()))
        x['holm_adjusted_p'], x['holm_rank'] = holm(x.p_two_sided)
        x['excludes_0_after_holm'] = x.holm_adjusted_p < 0.05
        x['interval_excludes_0_uncorrected'] = (x.ci_lo > 0) | (x.ci_hi < 0)
        hrows.append(x)
    pd.concat(hrows, ignore_index=True).to_csv(out / 'a6_holm.csv', index=False)
    # A6 subject-equal table
    pd.concat([pd.read_csv(OUT / 'a6' / g / 'a6_subject_equal.csv') for g in T.GROUPS], ignore_index=True).to_csv(
        out / 'a6_subject_equal.csv', index=False)
    # A7 merged with the stored output phase (registered reading for RhythmFormer)
    rows = []
    rf3 = pd.read_csv(W / 'outputs' / '723' / 'A' / 't1_eval_rf3' / 'T1_RhythmFormer' / 'phase' / 'output_phase.csv')
    for g in T.GROUPS:
        st = pd.read_csv(t1 / g / 'phase' / 'output_phase.csv')
        if g == 'T1_RhythmFormer':
            st = pd.concat([st[~st.contrast.eq('(i)-(i-pc) PURE')], rf3], ignore_index=True)
        rec = pd.read_csv(OUT / 'a7' / g / 'a7_phase_sample.csv')
        m = st.merge(rec, on=['dataset', 'backbone', 'contrast', 'seeds', 'band'], suffixes=('', '_recomputed'), validate='one_to_one')
        assert len(m) == len(st) == 24, (g, len(m))
        m['selection_equal'] = (m.pairs == m.pairs_recomputed) & (m.windows == m.windows_recomputed)
        rows.append(m)
    a7 = pd.concat(rows, ignore_index=True)
    a7.to_csv(out / 'a7_output_phase_sample.csv', index=False)
    print('A7 selection equal', bool(a7.selection_equal.all()), 'A6 equals stored', bool(pd.concat(hrows).equals_stored.all()), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['a1', 'a45', 'a6', 'a7', 'summary'])
    ap.add_argument('group', nargs='?', choices=T.GROUPS)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--b', type=int, default=10000)
    a = ap.parse_args()
    t0 = time.time()
    if a.cmd == 'summary':
        cmd_summary()
    elif a.cmd == 'a7':
        cmd_a7(a.group)
    else:
        globals()[f'cmd_{a.cmd}'](a.group, a.workers, a.b)
    print(json.dumps(dict(cmd=a.cmd, group=a.group, seconds=round(time.time() - t0, 1))), flush=True)


if __name__ == '__main__':
    main()
