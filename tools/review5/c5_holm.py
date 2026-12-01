"""OPS2 7.22 C.5 (stored predictions only; post hoc after the fifth internal review, no tiers): Holm correction over the 24
confirmatory contrasts C1-C4 x PhysNet, RhythmFormer, FactorizePhys (matched) x MMPD-B (Q*) and MCD-rPPG test half, high-HR MAE.

Bootstrap replicates were not stored by the test run (only point and percentile interval). They are recomputed with the same
seed and draws: crossed subject x seed bootstrap of b1/boot.py (B = 10,000, default_rng(20261110), seeds 20261131-33 paired by
index), contrast a - c on the windows valid for both arms (tools/analysis_704.job_contrast path: S3.pair_windows,
boot.contrast_ci); the summarize loop of b1/boot.py is repeated here only to keep the replicate vector. Check: the recomputed
point and interval equal the stored confirmatory.csv values (cache/test/analysis/<ds>/<tag>/confirmatory.csv, primary, HAR).
Two-sided bootstrap p = 2 min(P(D* <= 0), P(D* >= 0)) over the finite replicates (capped at 1); Holm step-down over the 24 p
at 0.05 (adjusted p_(k) = max_{j<=k} min(1, (24 - j + 1) p_(j))).
Writes outputs/722/C/c5_holm.csv (one row per contrast) and c5_holm_summary.csv (refuses to overwrite).
Usage (main environment): c5_holm.py
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'a9_eval'))
import a9_groups as G9  # noqa: E402
from a9_e2e3 import A, AB, CONF, np, pd  # noqa: E402

W = Path(__file__).resolve().parents[2]
OUT = W / 'outputs' / '722' / 'C'
BB = ('PhysNet', 'RhythmFormer', 'FactorizePhys (matched)')
TAG = {'MMPD': 'automatic', 'MCD': 'halves'}


def reps_contrast(ga, gc):
    boot = A.boot
    ga, gc, nw = A.S3.pair_windows(ga, gc)
    subjects = boot.numeric_subject_order(set(ga.subject_id) | set(gc.subject_id))
    sa, sb = boot.Sample(ga, subjects, CONF), boot.Sample(gc, subjects, CONF)

    def f(Wt):
        va, vb = boot.per_seed(sa, A.m_all, Wt), boot.per_seed(sb, A.m_all, Wt)
        return {sd: {'MAE_high': va[sd]['MAE_high'] - vb[sd]['MAE_high']} for sd in CONF}
    full = f(np.ones((1, len(subjects))))
    point = float(np.nanmean([full[sd]['MAE_high'][0] for sd in CONF]))
    b, chunk = boot.B, 500
    isub, iseed = boot.draws(len(subjects), len(CONF), b)
    reps = np.empty(b)
    for a in range(0, b, chunk):
        Wsub = boot.subject_weights(isub[a:a + chunk], len(subjects))
        vals = f(Wsub)
        stack = np.stack([vals[sd]['MAE_high'] for sd in CONF])
        chosen = stack[iseed[a:a + chunk].T, np.arange(Wsub.shape[0])[None, :]]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            reps[a:a + chunk] = np.nanmean(chosen, axis=0)
    return point, reps, nw, len(subjects)


def main():
    for n in ('c5_holm.csv', 'c5_holm_summary.csv'):
        if (OUT / n).exists():
            sys.exit(f'{n} exists')
    A.setup()
    assert A.boot.B == 10000
    stored = {ds: pd.read_csv(W / 'cache' / 'test' / 'analysis' / ds / TAG[ds] / 'confirmatory.csv') for ds in TAG}
    groups = {'PhysNet': 'E1_PhysNet', 'RhythmFormer': 'E1_RhythmFormer', 'FactorizePhys (matched)': 'E1_FPm'}
    rows = []
    for bb in BB:
        fr, _ = G9.frames(groups[bb])
        for ds in ('MMPD', 'MCD'):
            f = fr[ds]
            for name, a, c in A.PAIRS[:4]:
                pt, reps, nw, ns = reps_contrast(AB.sel(f, bb, a, CONF), AB.sel(f, bb, c, CONF))
                fin = reps[np.isfinite(reps)]
                lo, hi = float(np.nanpercentile(reps, 2.5)), float(np.nanpercentile(reps, 97.5))
                p = min(1.0, 2 * min(float((fin <= 0).mean()), float((fin >= 0).mean())))
                s = stored[ds]
                s = s[s.layer.eq('HAR') & s.backbone.eq(bb) & s.name.eq(name) & s.metric.eq('MAE_high')].iloc[0]
                rows.append(dict(dataset=G9.NAMES[ds], backbone=bb, contrast=name, arms=f'{a}-{c}', windows=nw, subjects=ns,
                                 point=pt, ci_lo=lo, ci_hi=hi, replicates_finite=len(fin), p_two_sided=p,
                                 stored_windows=int(s.windows), stored_point=s.point, stored_ci_lo=s.ci_lo, stored_ci_hi=s.ci_hi,
                                 equals_stored=bool(int(s.windows) == nw and abs(s.point - pt) < 1e-9 and abs(s.ci_lo - lo) < 1e-9
                                                    and abs(s.ci_hi - hi) < 1e-9)))
                print(rows[-1], flush=True)
    d = pd.DataFrame(rows)
    m = len(d)
    order = np.argsort(d.p_two_sided.to_numpy(), kind='stable')
    adj = np.empty(m)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * d.p_two_sided.iloc[i]))
        adj[i] = run
    d['holm_adjusted_p'] = adj
    d['holm_rank'] = np.argsort(order) + 1
    d['excludes_0_after_holm'] = d.holm_adjusted_p < 0.05
    d['interval_excludes_0_uncorrected'] = (d.ci_lo > 0) | (d.ci_hi < 0)
    d.to_csv(OUT / 'c5_holm.csv', index=False)
    summ = [dict(quantity='contrasts', value=m),
            dict(quantity='recomputed point, interval and windows equal to the stored values', value=int(d.equals_stored.sum())),
            dict(quantity='uncorrected 95% interval excludes 0', value=int(d.interval_excludes_0_uncorrected.sum())),
            dict(quantity='Holm-adjusted p < 0.05', value=int(d.excludes_0_after_holm.sum())),
            dict(quantity='Holm-adjusted p < 0.05: contrasts',
                 value='; '.join(f'{r.contrast} {r.backbone} {r.dataset}' for r in d[d.excludes_0_after_holm].itertuples()))]
    pd.DataFrame(summ).to_csv(OUT / 'c5_holm_summary.csv', index=False)
    print(pd.DataFrame(summ).to_string(), flush=True)


if __name__ == '__main__':
    main()
