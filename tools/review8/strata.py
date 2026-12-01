"""OPS2 7.25e: C1, C2 and (ii-lag) - (ii-pc) within the recordings before and after exercise (stored test outputs only; no
inference, no training). Definitions in docs/REVIEW8_STRATA.txt (written before any stratified value).

Windows: the confirmatory windows of 7.25c (tools/review7/postexercise_overlap.py, imported unchanged; frames of
tools/a11/t1_eval.py): MCD-rPPG test half 1,474 (616 high-HR), VIPL-HR primary set 2,657 (213), HAR. Each contrast on the
windows valid for every key of both arms inside the step-(b) support (eval5/stage3_analyze.py pair_windows, unchanged),
then divided by stratum: MCD-rPPG session state before / after; VIPL-HR scene v7 / other.
Arms (0), (ii), (ii-pc), (ii-lag) of PhysNet, RhythmFormer and matched FactorizePhys, seeds 20261131-33 paired by number.
Contrasts C1 = (ii-pc) - (0), C2 = (ii-pc) - (ii), (ii-lag) - (ii-pc); high-HR MAE and high-HR signed error (b1/boot.py m1).
Intervals: b1/boot.py contrast_ci (crossed subject x seed bootstrap, B = 10,000, default_rng(20261110), 95% percentile)
within the stratum; differences between strata C1(after) - C1(before), C1(v7) - C1(other) in the same replicate, subjects
drawn from the union of the two strata (the form of tools/analysis_704.py diff4, with m1).
Checks before writing: the high-HR windows and subjects of each stratum equal 7.25c; the set 'high' equals reference HR >= 100;
C1 and C2 pair on the confirmatory windows; the same computation on both strata together reproduces the stored full-set rows
(results/test_run/MCD-test/{confirmatory,secondary}.csv, results/vipl/primary_c1/confirmatory.csv,
results/vipl/secondary_checkpoints_c2/secondary_checkpoints.csv) to 1e-9. Any failure stops before writing.
Writes outputs/725e/{strata_counts,strata_contrasts,strata_interactions,checks,full_set_check}.csv and sentence.txt
(refuses to overwrite). Usage (main environment): strata.py
"""
import os  # noqa: E402
os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
import io  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'review7'))
import postexercise_overlap as PO  # noqa: E402  (7.25c, unchanged)

T = PO.T
W = PO.W
OUT = W / 'outputs' / '725e'
REPO = W / 'cache' / 'public_main'
SEEDS = [20261131, 20261132, 20261133]
B = 10000
BACKBONES = ('PhysNet', 'RhythmFormer', 'FactorizePhys (matched)')
SHORT = {'PhysNet': 'PhysNet', 'RhythmFormer': 'RhythmFormer', 'FactorizePhys (matched)': 'FactorizePhys'}
CONTRASTS = [('C1', '(ii-pc)', '(0)'), ('C2', '(ii-pc)', '(ii)'), ('(ii-lag)-(ii-pc)', '(ii-lag)', '(ii-pc)')]
METRICS = ('MAE_high', 'signed_error_high')
STRATA = {'MCD-rPPG test': ('state', ('before', 'after')), 'VIPL-HR': ('scene', ('v7', 'other'))}
DIFF = {'MCD-rPPG test': ('after', 'before'), 'VIPL-HR': ('v7', 'other')}  # C1(first) - C1(second)
EXPECT = {('MCD-rPPG test', 'before'): (213, 28), ('MCD-rPPG test', 'after'): (403, 61), ('VIPL-HR', 'v7'): (183, 55),
          ('VIPL-HR', 'other'): (30, None)}
STORED = {'MCD-rPPG test': [('results/test_run/MCD-test/confirmatory.csv', 'primary', 'draft_rule'),
                            ('results/test_run/MCD-test/secondary.csv', 'primary', 'draft_rule')],
          'VIPL-HR': [('results/vipl/primary_c1/confirmatory.csv', 'primary', 'primary'),
                      ('results/vipl/secondary_checkpoints_c2/secondary_checkpoints.csv', 'exploratory_arms', 'primary')]}
TOL = 1e-9
MIN_HIGH, MIN_SUBJ = 50, 10


def stratum_of(ds, f, recs):
    if ds == 'MCD-rPPG test':
        root = T.A.PARTS['test']['root'] / 'stage1' / 'MCD'
        ref = pd.read_csv(root / 'references.csv', usecols=['recording_id', 'state'], dtype=str).drop_duplicates()
        assert ref.recording_id.is_unique
        st = dict(zip(ref.recording_id, ref.state))
        val = {r: str(st.get(r, 'NOT IN THE WINDOW LIST')) for r in recs}
        strat = {r: v if v in ('before', 'after') else 'UNDETERMINED' for r, v in val.items()}
    else:
        val = {r: PO.vipl_scene(r) for r in recs}
        strat = {r: 'v7' if v == 'v7' else 'other' if re.fullmatch(r'v\d+(?:-\d+)?', v) else 'UNDETERMINED' for r, v in val.items()}
    bad = sorted({v for r, v in val.items() if strat[r] == 'UNDETERMINED'})
    assert not bad, f'{ds}: undetermined metadata values {bad}'
    return strat, val


def high_replicates_missing(subjects, high_subjects, b=B):
    """Replicates whose drawn subjects hold no high-HR window (the metric has no value there)."""
    isub, _ = T.A.boot.draws(len(subjects), len(SEEDS), b)
    hi = np.array([s in high_subjects for s in subjects])
    return int((~hi[isub].any(axis=1)).sum())


def diff_strata(pa, pc, qa, qc, b=B):
    """[(pa - pc) - (qa - qc)] per seed in the same replicate; subjects from the union of both strata (analysis_704.diff4 form)."""
    boot = T.A.boot
    subjects = boot.numeric_subject_order(set(pa.subject_id) | set(pc.subject_id) | set(qa.subject_id) | set(qc.subject_id))
    smp = [boot.Sample(x, subjects, SEEDS) for x in (pa, pc, qa, qc)]

    def f(Wt):
        v = [boot.per_seed(s, boot.m1, Wt) for s in smp]
        return {sd: {k: (v[0][sd][k] - v[1][sd][k]) - (v[2][sd][k] - v[3][sd][k]) for k in v[0][sd]} for sd in SEEDS}
    return boot.summarize(f, subjects, SEEDS, b), subjects


def stored_rows(ds):
    out = []
    for path, analysis, pop in STORED[ds]:
        b = subprocess.run(['git', '-C', str(REPO), 'show', f'public-main:{path}'], capture_output=True, check=True,
                           env={'GIT_OPTIONAL_LOCKS': '0', 'PATH': '/usr/bin:/bin'}).stdout
        d = pd.read_csv(io.BytesIO(b))
        d = d[d.analysis.eq(analysis) & d.population.eq(pop) & d.layer.eq('HAR') & d.metric.isin(METRICS)]
        out.append(d[['backbone', 'contrast', 'metric', 'windows', 'subjects', 'point', 'ci_lo', 'ci_hi']].assign(source=path))
    d = pd.concat(out, ignore_index=True).drop_duplicates(['backbone', 'contrast', 'metric', 'windows', 'subjects', 'point', 'ci_lo', 'ci_hi'])
    assert not d.duplicated(['backbone', 'contrast', 'metric']).any()
    return d.set_index(['backbone', 'contrast', 'metric'])


def main():
    names = ('strata_counts.csv', 'strata_contrasts.csv', 'strata_interactions.csv', 'checks.csv', 'full_set_check.csv', 'sentence.txt')
    for n in names:
        if (OUT / n).exists():
            sys.exit(f'{OUT / n} exists')
    T.A.setup()
    boot, S3 = T.A.boot, T.A.S3
    fr = T.frames('T1_PhysNet')
    counts, rows, inter, checks, full = [], [], [], [], []

    def check(ds, what, expected, value, passed):
        checks.append(dict(dataset=ds, check=what, expected=str(expected), value=str(value), passed=bool(passed)))
        if not passed:
            print(pd.DataFrame(checks).to_string())
            sys.exit(f'check failed: {ds}: {what}; nothing written')

    for ds_key in ('MCD', 'VIPL'):
        f = fr[ds_key]
        ds = T.NAMES[ds_key]
        field, order = STRATA[ds]
        w = PO.confirmatory_windows(f)
        got = (len(w), int((w.reference_HR >= 100).sum()), w[w.reference_HR >= 100].subject_id.nunique())
        check(ds, 'confirmatory windows, high-HR windows and their subjects equal Table I', PO.EXPECTED[ds], got, got == PO.EXPECTED[ds])
        strat, val = stratum_of(ds, f, sorted(w.recording_id.unique()))
        w = w.assign(stratum=w.recording_id.map(strat), value=w.recording_id.map(val))
        conf_windows = set(w.window_id)
        for s in order:
            g = w[w.stratum.eq(s)]
            h = g[g.reference_HR >= 100]
            exp_w, exp_s = EXPECT[(ds, s)]
            check(ds, f'stratum {s}: high-HR windows equal 7.25c', exp_w, len(h), len(h) == exp_w)
            if exp_s is not None:
                check(ds, f'stratum {s}: subjects with high-HR windows equal 7.25c', exp_s, h.subject_id.nunique(), h.subject_id.nunique() == exp_s)
            q1, med, q3 = np.percentile(h.reference_HR.to_numpy(float), [25, 50, 75])
            counts.append(dict(dataset=ds, metadata_field=field, stratum=s, values=', '.join(sorted(g.value.unique())),
                               recordings=g.recording_id.nunique(), windows=len(g), subjects=g.subject_id.nunique(),
                               recordings_high=h.recording_id.nunique(), windows_high=len(h), subjects_high=h.subject_id.nunique(),
                               reference_HR_high_median=med, reference_HR_high_q1=q1, reference_HR_high_q3=q3,
                               rule1_met=bool(len(h) >= MIN_HIGH and h.subject_id.nunique() >= MIN_SUBJ)))
        st = stored_rows(ds)
        for bb in BACKBONES:
            paired = {}
            for name, a, c in CONTRASTS:
                ga, gc = T.AB.sel(f, bb, a, SEEDS), T.AB.sel(f, bb, c, SEEDS)
                assert ga is not None and gc is not None, (ds, bb, a, c)
                ga, gc, nw = S3.pair_windows(ga, gc)
                assert ga.key.nunique() == 3 and gc.key.nunique() == 3, (ds, bb, name)
                pw = set(ga.window_id)
                assert ga.recording_id.isin(list(strat)).all() and gc.recording_id.isin(list(strat)).all(), (ds, bb, name)
                if name in ('C1', 'C2'):
                    check(ds, f'{SHORT[bb]} {name}: paired windows are the confirmatory windows', len(conf_windows), nw, pw == conf_windows)
                hs = (ga.set.eq('high') == (ga.reference_HR >= 100)).all() and (gc.set.eq('high') == (gc.reference_HR >= 100)).all()
                check(ds, f'{SHORT[bb]} {name}: high set equals reference HR >= 100', True, hs, hs)
                # code path: both strata together reproduce the stored full-set rows
                pt, ci = boot.contrast_ci(ga, gc, SEEDS, boot.m1, B)
                for m in METRICS:
                    ref = st.loc[(bb, f'{a}-{c}', m)]
                    d = dict(dataset=ds, backbone=bb, contrast=f'{a}-{c}', metric=m, source=ref.source,
                             windows=nw, windows_stored=int(ref.windows), subjects=ga.subject_id.nunique(), subjects_stored=int(ref.subjects),
                             point=pt[m], point_stored=ref.point, ci_lo=ci[m][0], ci_lo_stored=ref.ci_lo, ci_hi=ci[m][1], ci_hi_stored=ref.ci_hi)
                    d['max_abs_difference'] = max(abs(d['point'] - d['point_stored']), abs(d['ci_lo'] - d['ci_lo_stored']),
                                                  abs(d['ci_hi'] - d['ci_hi_stored']))
                    d['passed'] = d['windows'] == d['windows_stored'] and d['subjects'] == d['subjects_stored'] and d['max_abs_difference'] <= TOL
                    full.append(d)
                    check(ds, f'{SHORT[bb]} {name} {m}: both strata together equal the stored full-set row',
                          f"{ref.point:.12g} [{ref.ci_lo:.12g}, {ref.ci_hi:.12g}] n={int(ref.windows)}",
                          f"{pt[m]:.12g} [{ci[m][0]:.12g}, {ci[m][1]:.12g}] n={nw}", d['passed'])
                for s in order:
                    keep = ga.recording_id.map(strat).eq(s)
                    sa, sc = ga[keep.to_numpy()], gc[gc.recording_id.map(strat).eq(s).to_numpy()]
                    assert set(sa.window_id) == set(sc.window_id)
                    paired[(name, s)] = (sa, sc)
                    pt, ci = boot.contrast_ci(sa, sc, SEEDS, boot.m1, B)
                    subjects = boot.numeric_subject_order(set(sa.subject_id) | set(sc.subject_id))
                    hsub = set(sa[sa.set.eq('high')].subject_id)
                    miss = high_replicates_missing(subjects, hsub)
                    win = sa.drop_duplicates('window_id')
                    for m in METRICS:
                        rows.append(dict(dataset=ds, metadata_field=field, stratum=s, backbone=SHORT[bb], contrast_name=name,
                                         contrast=f'{a}-{c}', windows=win.window_id.nunique(), windows_high=int(win.set.eq('high').sum()),
                                         subjects=len(subjects), subjects_high=len(hsub), seeds='20261131-20261133', B=B, metric=m,
                                         point=pt[m], ci_lo=ci[m][0], ci_hi=ci[m][1], replicates_without_high_windows=miss))
            first, second = DIFF[ds]
            pa, pc = paired[('C1', first)]
            qa, qc = paired[('C1', second)]
            (pt, ci), subjects = diff_strata(pa, pc, qa, qc)
            both = set(pa.subject_id) & set(qa.subject_id)
            hp, hq = set(pa[pa.set.eq('high')].subject_id), set(qa[qa.set.eq('high')].subject_id)
            isub, _ = boot.draws(len(subjects), len(SEEDS), B)
            miss = int(((~np.isin(np.array(subjects), list(hp))[isub].any(1)) | (~np.isin(np.array(subjects), list(hq))[isub].any(1))).sum())
            for m in METRICS:
                inter.append(dict(dataset=ds, metadata_field=field, backbone=SHORT[bb], contrast_name='C1', contrast='(ii-pc)-(0)',
                                  difference=f'C1({first}) - C1({second})', windows_first=pa.window_id.nunique(),
                                  windows_high_first=int(pa.drop_duplicates('window_id').set.eq('high').sum()),
                                  windows_second=qa.window_id.nunique(), windows_high_second=int(qa.drop_duplicates('window_id').set.eq('high').sum()),
                                  subjects=len(subjects), subjects_in_both_strata=len(both), seeds='20261131-20261133', B=B, metric=m,
                                  point=pt[m], ci_lo=ci[m][0], ci_hi=ci[m][1], replicates_without_value=miss))
            print(ds, bb, 'done', flush=True)

    counts, rows, inter = pd.DataFrame(counts), pd.DataFrame(rows), pd.DataFrame(inter)
    # reporting rules 1 and 2 (docs/REVIEW8_STRATA.txt)
    before = counts[(counts.dataset == 'MCD-rPPG test') & (counts.stratum == 'before')].iloc[0]
    est, notest, above = [], [], []
    c1 = rows[(rows.dataset == 'MCD-rPPG test') & rows.stratum.eq('before') & rows.contrast_name.eq('C1') & rows.metric.eq('MAE_high')]
    for bb in ('PhysNet', 'RhythmFormer', 'FactorizePhys'):
        r = c1[c1.backbone.eq(bb)].iloc[0]
        (est if r.ci_hi < 0 else above if r.ci_lo > 0 else notest).append(bb)

    def join(x):
        return x[0] if len(x) == 1 else ', '.join(x[:-1]) + ' and ' + x[-1]
    if not before.rule1_met:
        sentence = '(no sentence: the stratum before fails rule 1)'
    elif est and notest:
        sentence = f'C1 was also established within the MCD-test recordings before exercise for {join(est)}, and not established for {join(notest)}.'
    elif est:
        sentence = f'C1 was also established within the MCD-test recordings before exercise for {join(est)}.'
    elif notest:
        sentence = f'C1 was not established within the MCD-test recordings before exercise for {join(notest)}.'
    else:
        sentence = '(no sentence)'
    if above:
        sentence += f' [interval above 0, not covered by rule 2, left to the PI: {join(above)}]'
    OUT.mkdir(parents=True, exist_ok=True)
    counts.to_csv(OUT / 'strata_counts.csv', index=False)
    rows.to_csv(OUT / 'strata_contrasts.csv', index=False)
    inter.to_csv(OUT / 'strata_interactions.csv', index=False)
    pd.DataFrame(checks).to_csv(OUT / 'checks.csv', index=False)
    pd.DataFrame(full).to_csv(OUT / 'full_set_check.csv', index=False)
    (OUT / 'sentence.txt').write_text(f'established: {est}\nnot established: {notest}\nabove 0: {above}\n{sentence}\n')
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 30)
    print(counts.to_string())
    print(rows.to_string())
    print(inter.to_string())
    print('checks', len(checks), 'all passed', all(c['passed'] for c in checks))
    print(sentence)


if __name__ == '__main__':
    main()
