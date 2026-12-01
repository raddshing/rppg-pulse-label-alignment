"""OPS2 7.22 C.3 (stored outputs only; post hoc after the fifth internal review, no tiers): level-independent measures of the
alignment contrasts, PURE and UBFC-rPPG training side by side.

Contrasts: C2 = (ii-pc) - (ii), C3 = (i-pc) - (i), (i) - (i-simple), (ii-lag) - (ii-pc).
Measures: mean signed error high / low (prediction - reference), high-HR hit rate (|p - r| <= 3.515625 bpm), high-HR
Spearman rank correlation, MAE high / low / all.
Scope: PURE training (MMPD-B Q*, MCD-rPPG test half, VIPL-HR primary set; seeds 20261131-33), E1 (UBFC-rPPG whole list,
A9 item 1), B1 (UBFC-rPPG U-low, A10; arms (ii) are not in B1, so only C3 and (i) - (i-simple)).
Stored values are collected: PURE MMPD-B / MCD-rPPG test: cache/test/analysis/<ds>/<tag>/{confirmatory,secondary}.csv
(primary, HAR); PURE VIPL-HR: cache/vipl707/stage_c1/VIPL/confirmatory.csv and stage_c2/VIPL/secondary_checkpoints.csv
(analysis exploratory_arms); E1: outputs/a9_eval/E1_<b>/run/contrasts.csv; B1: outputs/720/eval/B1_<b>/run/contrasts.csv.
Values not stored (PURE hit rate; E1 (i) - (i-simple)) are computed with the same code as E1/B1 (tools/a9_eval: frames,
AB.sel, tools/analysis_704.job_contrast with m_all: windows valid for both arms, crossed subject x seed bootstrap,
B = 10,000, default_rng(20261110)). For PURE every measure is computed this way too and compared with the stored value
(c3_checks.csv: the windows and values must agree).
Writes outputs/722/C/c3_level_free.csv and c3_checks.csv (refuses to overwrite). Usage (main environment): c3_level_free.py [WORKERS]
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'a9_eval'))
import a9_groups as G9  # noqa: E402
from a9_e2e3 import A, AB, CONF, np, pd  # noqa: E402

W = Path(__file__).resolve().parents[2]
OUT = W / 'outputs' / '722' / 'C'
KEEP = ['signed_error_high', 'signed_error_low', 'hit_high', 'spearman_high', 'MAE_high', 'MAE_low', 'MAE_all']
CONTRASTS = [('C2', '(ii-pc)', '(ii)'), ('C3', '(i-pc)', '(i)'), ('(i)-(i-simple)', '(i)', '(i-simple)'),
             ('(ii-lag)-(ii-pc)', '(ii-lag)', '(ii-pc)')]
DS = {'MMPD': 'MMPD-B', 'MCD': 'MCD-rPPG test', 'VIPL': 'VIPL-HR'}
GROUP = {'PhysNet': 'E1_PhysNet', 'FactorizePhys (matched)': 'E1_FPm', 'RhythmFormer': 'E1_RhythmFormer'}
B1G = {'PhysNet': 'B1_PhysNet', 'FactorizePhys (matched)': 'B1_FPm', 'RhythmFormer': 'B1_RhythmFormer'}


def ubfc(arm):
    return f'({arm.strip("()")}-ubfc)'


def b1(arm):
    return f'({arm.strip("()")}-b1low)'


def stored_pure():
    rows = []
    for ds, tag in (('MMPD', 'automatic'), ('MCD', 'halves')):
        for f in ('confirmatory', 'secondary'):
            d = pd.read_csv(W / 'cache' / 'test' / 'analysis' / ds / tag / f'{f}.csv')
            rows.append(d.assign(source=f'test run {f}.csv'))
    rows.append(pd.read_csv(W / 'cache/vipl707/stage_c1/VIPL/confirmatory.csv').assign(source='VIPL-HR stage (c1) confirmatory.csv'))
    s2 = pd.read_csv(W / 'cache/vipl707/stage_c2/VIPL/secondary_checkpoints.csv')
    rows.append(s2[s2.analysis.eq('exploratory_arms')].assign(source='VIPL-HR stage (c2) secondary_checkpoints.csv'))
    d = pd.concat(rows, ignore_index=True)
    d = d[d.layer.eq('HAR')]
    out = []
    for name, a, c in CONTRASTS:
        q = d[d.contrast.eq(f'{a}-{c}')]
        for r in q.itertuples():
            out.append(dict(corpus='PURE', dataset=r.dataset if r.dataset in DS.values() else DS.get(r.dataset, r.dataset),
                            backbone=r.backbone, contrast=name, metric=r.metric, windows=r.windows, subjects=r.subjects,
                            point=r.point, ci_lo=r.ci_lo, ci_hi=r.ci_hi, source=r.source))
    return pd.DataFrame(out)


def stored_ubfc():
    out = []
    for bb in GROUP:
        e = pd.read_csv(W / 'outputs' / 'a9_eval' / GROUP[bb] / 'run' / 'contrasts.csv')
        b = pd.read_csv(W / 'outputs' / '720' / 'eval' / B1G[bb] / 'run' / 'contrasts.csv')
        for name, a, c in CONTRASTS:
            for corpus, d, f, src in (('E1', e, ubfc, 'A9 E1 contrasts.csv'), ('B1', b, b1, 'A10 B1 contrasts.csv')):
                for r in d[d.contrast.eq(f'{f(a)}-{f(c)}')].itertuples():
                    out.append(dict(corpus=corpus, dataset=r.dataset, backbone=r.backbone, contrast=name, metric=r.metric,
                                    windows=r.windows, subjects=r.subjects, point=r.point, ci_lo=r.ci_lo, ci_hi=r.ci_hi,
                                    source=src))
    return pd.DataFrame(out)


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    for n in ('c3_level_free.csv', 'c3_checks.csv'):
        if (OUT / n).exists():
            sys.exit(f'{n} exists')
    A.setup()
    t0 = time.time()
    sp, su = stored_pure(), stored_ubfc()
    comp = []
    for bb, g in GROUP.items():
        fr, _ = G9.frames(g)
        jobs = []
        for ds, f in fr.items():
            base = dict(dataset=G9.NAMES[ds], backbone=bb)
            for name, a, c in CONTRASTS:
                ga, gc = AB.sel(f, bb, a, CONF), AB.sel(f, bb, c, CONF)
                if ga is not None and gc is not None:
                    jobs.append(('contrast', CONF, (dict(base, corpus='PURE', contrast=name), ga, gc, 10000)))
            ga, gc = AB.sel(f, bb, ubfc('(i)'), CONF), AB.sel(f, bb, ubfc('(i-simple)'), CONF)
            if ga is not None and gc is not None:
                jobs.append(('contrast', CONF, (dict(base, corpus='E1', contrast='(i)-(i-simple)'), ga, gc, 10000)))
        res = AB.execute(jobs, workers, f'c3 {g}')
        comp += [dict(r, source='computed now (same code as E1/B1)') for r in res['contrast']]
        print(g, 'done', round(time.time() - t0), flush=True)
    comp = pd.DataFrame(comp)
    comp = comp[comp.metric.isin(KEEP)]
    # checks: PURE computed vs stored (metrics stored)
    chk = []
    for r in comp[comp.corpus.eq('PURE')].itertuples():
        s = sp[(sp.dataset.eq(r.dataset)) & sp.backbone.eq(r.backbone) & sp.contrast.eq(r.contrast) & sp.metric.eq(r.metric)]
        if len(s):
            s = s.iloc[0]
            chk.append(dict(dataset=r.dataset, backbone=r.backbone, contrast=r.contrast, metric=r.metric,
                            windows_stored=int(s.windows), windows_computed=int(r.windows),
                            abs_diff_point=abs(s.point - r.point), abs_diff_ci_lo=abs(s.ci_lo - r.ci_lo),
                            abs_diff_ci_hi=abs(s.ci_hi - r.ci_hi)))
    chk = pd.DataFrame(chk)
    # final table: stored where it exists, computed otherwise
    rows = []
    st = pd.concat([sp, su], ignore_index=True)
    st = st[st.metric.isin(KEEP)]
    have = {(r.corpus, r.dataset, r.backbone, r.contrast, r.metric) for r in st.itertuples()}
    rows.append(st)
    add = comp[[(r.corpus, r.dataset, r.backbone, r.contrast, r.metric) not in have for r in comp.itertuples()]]
    rows.append(add[['corpus', 'dataset', 'backbone', 'contrast', 'metric', 'windows', 'subjects', 'point', 'ci_lo', 'ci_hi', 'source']])
    out = pd.concat(rows, ignore_index=True)
    out['metric'] = pd.Categorical(out.metric, KEEP, ordered=True)
    out['corpus'] = pd.Categorical(out.corpus, ['PURE', 'E1', 'B1'], ordered=True)
    out = out.sort_values(['contrast', 'dataset', 'backbone', 'corpus', 'metric'])
    out.to_csv(OUT / 'c3_level_free.csv', index=False)
    chk.to_csv(OUT / 'c3_checks.csv', index=False)
    print('rows', len(out), 'checks', len(chk), 'windows equal', int((chk.windows_stored == chk.windows_computed).sum()),
          'max |diff| point', chk.abs_diff_point.max(), 'ci', max(chk.abs_diff_ci_lo.max(), chk.abs_diff_ci_hi.max()), flush=True)


if __name__ == '__main__':
    main()
