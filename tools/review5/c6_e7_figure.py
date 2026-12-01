"""OPS2 7.22 C.6 (stored outputs only; no new inference): one CSV for the E7 figure (FactorizePhys matched, alpha levels
0, 0.25, 0.5, 0.75, 1 = (ii-pc), (ii-a0.25), (ii-a0.5), (ii-a0.75), (ii-lag); MMPD-B Q*, MCD-rPPG test half, VIPL-HR primary).

Per alpha and test set: high-HR MAE (point = mean over seeds 20261131-33) with its interval, the difference against
alpha = 0 with its interval, and the mean absolute f* phase error of the level (A9 E7 table: 0, 21, 42, 63, 78 deg).
Values of alpha 0.25-0.75 and their differences are those stored by the A9 E467 analysis (outputs/a9_eval/E467/run/
arms.csv, contrasts.csv; tools/analysis_704.job_arm / job_contrast). Alpha 0 ((ii-pc)) and 1 ((ii-lag)) and the
difference (ii-lag) - (ii-pc) are not stored in that form; they are computed with the same code on the same frames
(tools/a9_eval/a9_groups.frames('E467'); arm values on the windows valid for every key of the arm, differences on the
windows valid for both arms; crossed bootstrap B = 10,000, default_rng(20261110)). The E7 slope's common support is in
E7_slope.csv and is not repeated here.
Writes outputs/722/C/c6_e7_figure.csv (refuses to overwrite). Usage (main environment): c6_e7_figure.py [WORKERS]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'a9_eval'))
import a9_groups as G9  # noqa: E402
from a9_e2e3 import A, AB, CONF, pd  # noqa: E402

W = Path(__file__).resolve().parents[2]
OUT = W / 'outputs' / '722' / 'C' / 'c6_e7_figure.csv'
E = W / 'outputs' / 'a9_eval' / 'E467' / 'run'
FP = 'FactorizePhys (matched)'


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    if OUT.exists():
        sys.exit('exists')
    A.setup()
    fr, _ = G9.frames('E467')
    jobs = []
    for ds, f in fr.items():
        base = dict(dataset=G9.NAMES[ds], backbone=FP)
        for arm, a in (('(ii-pc)', 0.0), ('(ii-lag)', 1.0)):
            jobs.append(('arm', CONF, (dict(base, arm=arm, alpha=a), AB.sel(f, FP, arm, CONF), 10000)))
        jobs.append(('contrast', CONF, (dict(base, alpha=1.0, contrast='(ii-lag)-(ii-pc)'), AB.sel(f, FP, '(ii-lag)', CONF),
                                        AB.sel(f, FP, '(ii-pc)', CONF), 10000)))
    res = AB.execute(jobs, workers, 'c6 E7')
    arms = pd.concat([pd.DataFrame(res['arm']).assign(source='computed now (same code)'),
                      pd.read_csv(E / 'arms.csv').query("backbone == @FP and arm.str.startswith('(ii-a')", engine='python')
                      .assign(source='A9 E467 arms.csv')], ignore_index=True)
    con = pd.concat([pd.DataFrame(res['contrast']).assign(source='computed now (same code)'),
                     pd.read_csv(E / 'contrasts.csv').query("backbone == @FP and contrast.str.startswith('(ii-a')", engine='python')
                     .assign(source='A9 E467 contrasts.csv')], ignore_index=True)
    ph = pd.read_csv(E / 'E7_phase_error.csv').set_index('alpha')
    rows = []
    for ds in G9.NAMES.values():
        for a in (0.0, 0.25, 0.5, 0.75, 1.0):
            am = arms[arms.dataset.eq(ds) & arms.alpha.astype(float).eq(a) & arms.metric.eq('MAE_high')].iloc[0]
            r = dict(dataset=ds, backbone=FP, alpha=a, arm=am.arm, windows_arm=int(am.windows), subjects=int(am.subjects),
                     MAE_high_seed_mean=am.point, MAE_high_ci_lo=am.ci_lo, MAE_high_ci_hi=am.ci_hi,
                     mean_abs_phase_error_deg=float(ph.loc[a, 'mean_abs_phase_error_deg']),
                     median_abs_phase_error_deg=float(ph.loc[a, 'median_abs_phase_error_deg']), source_arm=am.source)
            if a > 0:
                c = con[con.dataset.eq(ds) & con.alpha.astype(float).eq(a) & con.metric.eq('MAE_high')].iloc[0]
                r.update(windows_difference=int(c.windows), difference_vs_alpha0=c.point, difference_ci_lo=c.ci_lo,
                         difference_ci_hi=c.ci_hi, source_difference=c.source)
            rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    print(out.to_string())


if __name__ == '__main__':
    main()
