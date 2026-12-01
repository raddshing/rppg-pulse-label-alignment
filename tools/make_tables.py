"""Rebuild the tables of the paper (Tables I-IV) and of its supplementary material (Tables S1-S6) from the aggregate CSV files
in results/. No data, model or prediction is read: every cell is one value of one row of one results file (or, for the
two editing variants of Table S6 that split the phase error, the mean and standard deviation of three per-seed rows).

Writes OUT/<table>.md (the table as printed, values rounded as in the paper; ** marks a 95% interval that excludes 0, as the
bold type of Tables II-IV; Table S1 has no bold type) and
OUT/cells.csv (every printed value with its file and line; line 1 is the header). Default OUT: outputs/paper_tables/.

Usage (Python 3.8 or later, standard library only):  python tools/make_tables.py [OUT]
"""
import csv
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'results'
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'outputs' / 'paper_tables'
_cache = {}
CELLS = []
TABLES = {}

FP, PN, RF = 'FactorizePhys (matched)', 'PhysNet', 'RhythmFormer'
BACKBONES = ((PN, 'PhysNet'), (FP, 'FactorizePhys'), (RF, 'RhythmFormer'))
TEST = (('MMPD-B', 'MMPD-B'), ('MCD-rPPG test', 'MCD-test'), ('VIPL-HR', 'VIPL-HR'))


def rows(rel):
    if rel not in _cache:
        with open(RES / rel, newline='') as f:
            _cache[rel] = [(i, r) for i, r in enumerate(csv.DictReader(f), 2)]
    return _cache[rel]


def one(rel, **flt):
    m = [(i, r) for i, r in rows(rel) if all(r[k] == str(v) for k, v in flt.items())]
    if len(m) != 1:
        raise SystemExit(f'{rel}: {len(m)} rows for {flt}')
    return m[0]


def val(rel, col, **flt):
    i, r = one(rel, **flt)
    return float(r[col]), (rel, i)


def num(x, d, sign=False):
    s = f'{x:.{d}f}'
    if s.startswith('-') and float(s) == 0:
        s = s[1:]
    if sign and not s.startswith('-'):
        s = '+' + s
    return s


def excl(lo, hi):
    return lo > 0 or hi < 0


def cell(table, row, col, printed, src, bold=False, value=None):
    CELLS.append(dict(table=table, row=row, column=col, printed=printed, bold=bold, file='results/' + src[0], line=src[1],
                      value='' if value is None else repr(value)))
    return ('**' + printed + '**') if bold else printed


def interval(table, row, col, rel, d, bold=True, **flt):
    i, r = one(rel, **flt)
    p, lo, hi = float(r['point']), float(r['ci_lo']), float(r['ci_hi'])
    s = f'{num(p, d, True)} [{num(lo, d, True)}, {num(hi, d, True)}]'
    return cell(table, row, col, s, (rel, i), bold and excl(lo, hi), (p, lo, hi))


def signed(table, row, col, rel, d, **flt):
    i, r = one(rel, **flt)
    p, lo, hi = float(r['point']), float(r['ci_lo']), float(r['ci_hi'])
    return cell(table, row, col, num(p, d, True), (rel, i), excl(lo, hi), (p, lo, hi)), p, excl(lo, hi)


def md(name, head, body):
    TABLES[name] = '\n'.join(['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)] +
                             ['| ' + ' | '.join(r) + ' |' for r in body]) + '\n'


# ----------------------------------------------------------------------------------------------------------- Table I
def table1():
    f = 'supplement/std_window_summary.csv'
    arms = {PN: [('(0)', 'No augmentation'), ('(i-simple)', 'Plain resampling'), ('(ii-pc)', 'Corrected editing')],
            RF: [('(0)', 'No augmentation'), ('(0B)', 'Own augmentation'), ('(i-simple)', 'Plain resampling'),
                 ('(ii-pc)', 'Corrected editing')]}
    arms[FP] = arms[PN]
    cols = (('High', 'MAE_high_mean'), ('Low', 'MAE_low_mean'), ('All', 'MAE_all_mean'), ('RMSE', 'RMSE_all_mean'),
            ('r', 'pearson_r_all_mean'))
    head = ['Backbone', 'Variant'] + [f'{t} {c}' for _, t in TEST for c, _ in cols]
    win = ['Windows (high-HR; high-HR subjects)', '']
    g = 'review7_counts/postexercise_overlap.csv'
    for ds, t in TEST:
        a, sa = val(g, 'windows', dataset=ds, band='all')
        h, sh = val(g, 'windows', dataset=ds, band='high (>= 100 bpm)')
        s, ss = val(g, 'subjects', dataset=ds, band='high (>= 100 bpm)')
        cell('I', 'Windows', t, f'{int(a):,}', sa)
        cell('I', 'Windows high', t, str(int(h)), sh)
        cell('I', 'Windows high subjects', t, str(int(s)), ss)
        win += [f'{int(a):,} ({int(h)}; {int(s)})'] + [''] * 4
    body = [win]
    for b, bn in BACKBONES:
        for arm, label in arms[b]:
            r = [bn, label]
            for ds, t in TEST:
                for c, col in cols:
                    x, src = val(f, col, test_set=ds, backbone=b, arm=arm)
                    r.append(cell('I', f'{bn} {label}', f'{t} {c}', num(x, 2), src, value=x))
            body.append(r)
    md('table_I', head, body)


# ---------------------------------------------------------------------------------------------------------- Table II
CONF = {'MMPD-B': ('test_run/MMPD-B/confirmatory.csv', dict(analysis='primary', dataset='MMPD', population='Qstar', layer='HAR')),
        'MCD-test': ('test_run/MCD-test/confirmatory.csv', dict(analysis='primary', dataset='MCD', population='draft_rule', layer='HAR')),
        'VIPL-HR': ('vipl/primary_c1/confirmatory.csv', dict(analysis='primary', dataset='VIPL-HR', population='primary', layer='HAR'))}
COMPARISONS = (('C1', 'Editing gain'), ('C2', 'Editing correction'), ('C3', 'Resampling correction'), ('C4', 'Editing vs. resampling'))


def table2():
    head = ['Comparison', 'Backbone', 'MMPD-B', 'MCD-test', 'VIPL-HR (external)']
    body = []
    for name, label in COMPARISONS:
        for b, bn in BACKBONES:
            r = [label, bn]
            for t in ('MMPD-B', 'MCD-test', 'VIPL-HR'):
                rel, flt = CONF[t]
                r.append(interval('II', f'{label} {bn}', t, rel, 2, backbone=b, name=name, metric='MAE_high', **flt))
            body.append(r)
    md('table_II', head, body)


# --------------------------------------------------------------------------------------------------------- Table III
E1 = {PN: 'a9/e1_physnet/E1_PhysNet', FP: 'a9/e1_factorizephys/E1_FactorizePhys', RF: 'a9/e1_rhythmformer/E1_RhythmFormer'}
PURE_SEC = {'MMPD-B': ('test_run/MMPD-B/secondary.csv', CONF['MMPD-B'][1]), 'MCD-rPPG test': ('test_run/MCD-test/secondary.csv', CONF['MCD-test'][1])}


def pure_sign(label, b, ds):
    """Sign of the PURE-training value of a Table III comparison, if its interval excludes 0 (for the double dagger)."""
    t = dict(TEST)[ds]
    rel, flt = CONF[t]
    name = {'Editing gain': 'C1', 'Edit. correction': 'C2', 'Resampl. correction': 'C3', 'Edit. vs. resampl.': 'C4'}.get(label)
    if name:
        i, r = one(rel, backbone=b, name=name, metric='MAE_high', **flt)
    elif label in ('Misalignment cost', 'Misal. - delay rule'):
        con = '(ii-lag)-(ii-pc)' if label == 'Misalignment cost' else '(ii-lag)-(ii)'
        if ds == 'VIPL-HR':
            rel = 'vipl/secondary_checkpoints_c2/secondary_checkpoints.csv'
            m = [r for _, r in rows(rel) if r['backbone'] == b and r['contrast'] == con and r['metric'] == 'MAE_high'
                 and r.get('layer', 'HAR') == 'HAR']
            if len(m) != 1:
                return None
            r = m[0]
        else:
            rel, flt = PURE_SEC[ds]
            m = [r for _, r in rows(rel) if r['backbone'] == b and r['contrast'] == con and r['metric'] == 'MAE_high'
                 and all(r.get(k) == v for k, v in flt.items())]
            if len(m) != 1:
                return None
            r = m[0]
    else:
        return None
    lo, hi = float(r['ci_lo']), float(r['ci_hi'])
    return (1 if float(r['point']) > 0 else -1) if excl(lo, hi) else None


def table3():
    head = ['Comparison'] + [f'{t} {x}' for _, t in TEST for x in ('P', 'F', 'R')]
    body = [['*All chunks*'] + [''] * 9]
    spec = [('No aug., absolute', None, '(0-ubfc)'), ('Editing gain', 'C1', None), ('Edit. correction', 'C2', None),
            ('Resampl. correction', 'C3', None), ('Edit. vs. resampl.', 'C4', None),
            ('Misalignment cost', None, '(ii-lag-ubfc)-(ii-pc-ubfc)'), ('Misal. - delay rule', 'R4', None),
            ('Resampling gain', None, '(i-simple-ubfc)-(0-ubfc)'), ('Edit. - plain res.', None, '(ii-pc-ubfc)-(i-simple-ubfc)')]
    for label, name, con in spec:
        r = [label]
        for ds, t in TEST:
            for b, bn in BACKBONES:
                col = f'{t} {bn[0]}'
                if label.startswith('No aug.'):
                    x, src = val(E1[b] + '_arms.csv', 'point', dataset=ds, experiment='E1', backbone=b, arm=con, metric='MAE_high')
                    r.append(cell('III', label, col, num(x, 1), src, value=x))
                    continue
                if name == 'R4':
                    rel = 'review4_reaggregation/e1_iilag_minus_ii/E1_iilag_minus_ii.csv'
                    s, p, e = signed('III', label, col, rel, 1, dataset=ds, backbone=b, metric='MAE_high')
                elif name:
                    s, p, e = signed('III', label, col, E1[b] + '_contrasts.csv', 1, dataset=ds, backbone=b, name=name,
                                     metric='MAE_high')
                else:
                    s, p, e = signed('III', label, col, E1[b] + '_contrasts.csv', 1, dataset=ds, backbone=b, contrast=con,
                                     metric='MAE_high')
                ps = pure_sign(label, b, ds) if e else None
                if ps is not None and ps * p < 0:
                    s += ' ‡'
                    CELLS[-1]['printed'] += ' ‡'
                r.append(s)
        body.append(r)
    body.append(['*Chunks below 100 bpm (low-HR training)*'] + [''] * 9)
    b1 = 'a10/B1_contrasts.csv'
    spec = [('No aug., absolute', None), ('Resampl. correction', dict(name='C3')),
            ('Resampling gain', dict(contrast='(i-simple-b1low)-(0-b1low)')),
            ('Recorded high HRs', dict(contrast='(0-b1fullm)-(0-b1low)')), ('Resampl. - recorded', 'direct')]
    for label, flt in spec:
        r = [label]
        for ds, t in TEST:
            for b, bn in BACKBONES:
                col = f'{t} {bn[0]}'
                if flt is None:
                    x, src = val('a10/B1_arms.csv', 'point', kind='arm', dataset=ds, backbone=b, arm='(0-b1low)', metric='MAE_high')
                    r.append(cell('III', label + ' (low-HR training)', col, num(x, 1), src, value=x))
                elif flt == 'direct':
                    r.append(signed('III', label, col, 'review5_reanalysis/c1_b1_direct.csv', 1, dataset=ds, backbone=b,
                                    contrast='(i-simple-b1low)-(0-b1fullm)', metric='MAE_high')[0])
                else:
                    r.append(signed('III', label + ' (low-HR training)', col, b1, 1, kind='contrast', dataset=ds, backbone=b,
                                    metric='MAE_high', **flt)[0])
        body.append(r)
    md('table_III', head, body)


# ---------------------------------------------------------------------------------------------------------- Table IV
def table4():
    head = ['Phase error'] + [f'{t} {x}' for _, t in TEST for x in ('High', 'Low')]
    body = []
    blocks = (('Low-HR resampling (UBFC-rPPG), PhysNet', 'A12_PhysNet', PN, 'E1', 'i', '-b1low'),
              ('Low-HR resampling (UBFC-rPPG), FactorizePhys', 'A12_FPm', FP, 'E1', 'i', '-b1low'),
              ('Pulse-rate editing (PURE), FactorizePhys', 'A12_FPm', FP, 'E2', 'ii', ''))
    for title, g, b, e, fam, suf in blocks:
        body.append([f'*{title}*'] + [''] * 6)
        both = '(i-R)' if fam == 'i' else '(ii-lag)'
        rows_ = (('Shared (bin mean)', f'({fam}-M)-({fam}-pc)'), ('Varying (bin-centered)', f'({fam}-D)-({fam}-pc)'),
                 ('Both (recording-wise)' if fam == 'i' else 'Both (misaligned)', f'{both}-({fam}-pc)'))
        for label, name in rows_:
            r = [label]
            for ds, t in TEST:
                for m, mn in (('MAE_high', 'High'), ('MAE_low', 'Low')):
                    r.append(signed('IV', f'{title}: {label}', f'{t} {mn}', f'a12/eval/{g}/contrasts.csv', 1, dataset=ds,
                                    experiment=e, backbone=b, name=name, metric=m)[0])
            body.append(r)
        name = f'{both}-({fam}-M)-({fam}-D)+({fam}-pc)'
        r = ['Interaction']
        for ds, t in TEST:
            for m, mn in (('MAE_high', 'High'), ('MAE_low', 'Low')):
                r.append(signed('IV', f'{title}: Interaction', f'{t} {mn}', f'a12/eval/{g}/interactions.csv', 1, dataset=ds,
                                experiment=e, backbone=b, name=name, metric=m)[0])
        body.append(r)
    md('table_IV', head, body)
    # note: RhythmFormer, low-HR resampling, three seeds (A11 T-1)
    for name, label in (('(i-R)-(i-pc) UBFC', 'recording-wise errors'), ('(i-M)-(i-pc) UBFC', 'bin-mean errors')):
        for ds, t in TEST:
            signed('IV note', f'RhythmFormer {label}', t, 'a11/t1/t1_contrasts.csv', 1, dataset=ds, backbone=RF, name=name,
                   metric='MAE_high')


# --------------------------------------------------------------------------------------------------------- Table S1
def table_s1():
    head = ['Backbone', 'Comparison', 'MMPD-B', 'MCD-test']
    body = []
    spec = (('Gain', 'C1', 'MAE_high'), ('Edit. corr.', 'C2', 'MAE_high'), ('Resampl. corr.', 'C3', 'MAE_high'),
            ('Edit. vs. res.', 'C4', 'MAE_high'), ('Gain, low HR', 'C1', 'MAE_low'), ('Edit. corr., low', 'C2', 'MAE_low'))
    for b, bn in BACKBONES:
        for label, name, m in spec:
            r = [bn, label]
            for t, ds in (('MMPD-B', 'MMPD'), ('MCD-test', 'MCD')):
                r.append(interval('S1', f'{bn} {label}', t, f'posthoc_P/{t}/contrasts.csv', 2, bold=False, dataset=ds, seeds='new',
                                  backbone=b, name=name, metric=m))
            body.append(r)
    md('table_S1', head, body)


# --------------------------------------------------------------------------------------------------------- Table S2
def table_s2():
    a = 'audit/cross_corpus/audit_cross_summary.csv'
    h = 'audit/harmonic_phase_703/da_by_decision.csv'
    p = 'supplement/polarity_summary.csv'
    cor = (('PURE', 'PURE', 'PURE'), ('UBFC-rPPG', 'UBFC-rPPG', 'UBFC-rPPG'), ('MMPD-A', 'MMPD-A', 'MMPD-A'),
           ('MCD-rPPG dev', 'MCD-rPPG dev', 'MCD-dev'))
    head = ['', 'PURE', 'UBFC-rPPG', 'MMPD-A', 'MCD-dev']
    body = []

    def add(label, fn):
        r = [label]
        for c, hc, pc in cor:
            r.append(fn(c, hc, pc, label))
        body.append(r)

    def g(col, d, sign=False):
        def fn(c, hc, pc, label):
            x, src = val(a, col, corpus=c)
            return cell('S2', label, pc, num(x, d, sign) if d is not None else str(int(x)), src, value=x)
        return fn

    add('Recordings', g('recordings', None))
    add('Median source HR (bpm)', g('source_HR_median_bpm', 1))

    def sign(c, hc, pc, label):
        x, src = val(a, 'majority_sign', corpus=c)
        n, src2 = val(a, 'majority_recordings', corpus=c)
        cell('S2', label + ' n', pc, str(int(n)), src2)
        return cell('S2', label, pc, ('-' if x < 0 else '+') + f' ({int(n)})', src, value=x)
    add('Sign of largest correlation (n)', sign)

    def lag(c, hc, pc, label):
        out = []
        for k in ('median', 'q25', 'q75'):
            x, src = val(a, f'majority_abs_max_lag_{k}_frames', corpus=c)
            s = f'{x:g}'
            out.append(cell('S2', f'{label} {k}', pc, s, src, value=x))
        return f'{out[0]} [{out[1]}, {out[2]}]'
    add('Its lag, median [quartiles]', lag)
    add('Largest correlation, median', g('abs_max_corr_median', 2))

    def harm(c, hc, pc, label):
        x, src = val(h, 'Delta_deg_median', corpus=hc, group='all recordings', decision='all')
        return cell('S2', label, pc, num(x, 0, True) + ' deg', src, value=x)
    add('Harmonic phase Delta, median', harm)
    add('Slope of signed lag on T0/2', g('slope_tau_signed_max_lag_vs_half_period_frames', 2, True))

    def rise(c, hc, pc, label):
        x, src = val(p, 'ratio_below_1', corpus=pc)
        n, src2 = val(p, 'recordings', corpus=pc)
        cell('S2', label + ' recordings', pc, str(int(n)), src2)
        return cell('S2', label, pc, f'{int(x)}/{int(n)}', src, value=x)
    add('Contact pulse rising faster than falling', rise)

    def ratio(c, hc, pc, label):
        x, src = val(p, 'rise_fall_ratio_median', corpus=pc)
        return cell('S2', label, pc, num(x, 2), src, value=x)
    add('Rise/fall time of contact pulse, median', ratio)
    md('table_S2', head, body)


# --------------------------------------------------------------------------------------------------------- Table S3
def table_s3():
    v = 'audit/editor_validity/validity360_summary.csv'
    u = 'audit/editor_validity/ubfc/ubfc_validity_cells.csv'
    d1 = 'review4_reaggregation/ubfc_editor_d1/ubfc_validity_cells_d1.csv'
    head = ['Corpus, notch, injection', 'POS 70-100', 'POS 100-140', 'CHROM 70-100', 'CHROM 100-140']
    body = []
    cols = [(rd, rg) for rd in ('POS', 'CHROM') for rg in ('70-100', '100-140')]

    def row(label, rel, col, **flt):
        r = [label]
        for rd, rg in cols:
            x, src = val(rel, col, model_view='PhysNet', reader=rd, layer='HAR', range=rg, **flt)
            r.append(cell('S3', label, f'{rd} {rg}', num(x, 3), src, value=x))
        body.append(r)
    row('PURE, unedited', v, 'unedited_hit_rate', mode='ii')
    row('PURE, f0, delay rule', v, 'target_hit_rate', mode='ii')
    row('PURE, f0, corrected', v, 'target_hit_rate', mode='ii-pc')
    row('UBFC-rPPG, unedited', u, 'unedited_hit_rate', notch='f0,2f0', mode='ii')
    row('UBFC-rPPG, f0, delay rule', u, 'target_hit_rate', notch='f0,2f0', mode='ii')
    row('UBFC-rPPG, f0, corrected', u, 'target_hit_rate', notch='f0,2f0', mode='ii-pc')
    row('UBFC-rPPG, f0, corrected, d=1', d1, 'target_hit_rate', notch='f0,2f0', mode='ii-pc', d_of_ii_pc='1')
    md('table_S3', head, body)


# --------------------------------------------------------------------------------------------------------- Table S5
def table_s5():
    f = 'supplement/std_recording_summary.csv'
    arms = {PN: [('(0)', 'No augmentation'), ('(i-simple)', 'Plain resampling'), ('(ii-pc)', 'Corrected editing')],
            RF: [('(0)', 'No augmentation'), ('(0B)', 'Own augmentation'), ('(i-simple)', 'Plain resampling'),
                 ('(ii-pc)', 'Corrected editing')]}
    arms[FP] = arms[PN]
    cols = (('MAE', 'MAE_mean'), ('RMSE', 'RMSE_mean'), ('MAPE (%)', 'MAPE_mean'), ('r', 'pearson_r_mean'))
    head = ['Backbone', 'Variant'] + [f'{t} {c}' for t in ('MMPD-B', 'MCD-test') for c, _ in cols]
    body = []
    for b, bn in BACKBONES:
        for arm, label in arms[b]:
            r = [bn, label]
            for ds, t in TEST[:2]:
                for c, col in cols:
                    x, src = val(f, col, test_set=ds, backbone=b, arm=arm)
                    r.append(cell('S5', f'{bn} {label}', f'{t} {c}', num(x, 2), src, value=x))
            body.append(r)
    md('table_S5', head, body)


# --------------------------------------------------------------------------------------------------------- Table S6
S6 = {PN: [('(0)', 'No augmentation'), ('(os)', 'Oversampling'), ('(i-simple)', 'Plain resampling'),
           ('(i-pc)', 'Lag-preserving resampling'), ('(i)', 'Delay-rule resampling'), ('(i-M)', 'Bin-mean errors'),
           ('(ii-pc)', 'Corrected editing'), ('(ii-lag)', 'Misaligned editing'), ('(ii)', 'Delay-rule editing'),
           ('(sham-pc)', 'Identity edit')],
      FP: [('(0)', 'No augmentation'), ('(os)', 'Oversampling'), ('(i-simple)', 'Plain resampling'),
           ('(i-pc)', 'Lag-preserving resampling'), ('(i)', 'Delay-rule resampling'), ('(i-M)', 'Bin-mean errors'),
           ('(ii-pc)', 'Corrected editing'), ('(ii-M)', 'Editing, bin-mean errors'), ('(ii-D)', 'Editing, bin-centered errors'),
           ('(ii-a0.25)', 'Partially misaligned, alpha=0.25'), ('(ii-a0.5)', 'Partially misaligned, alpha=0.5'),
           ('(ii-a0.75)', 'Partially misaligned, alpha=0.75'), ('(ii-lag)', 'Misaligned editing'), ('(ii)', 'Delay-rule editing'),
           ('(sham-pc)', 'Identity edit')],
      RF: [('(0)', 'No augmentation'), ('(0B)', 'Own augmentation'), ('(os)', 'Oversampling'), ('(i-simple)', 'Plain resampling'),
           ('(i-pc)', 'Lag-preserving resampling'), ('(i)', 'Delay-rule resampling'), ('(i-M)', 'Bin-mean errors'),
           ('(ii-pc)', 'Corrected editing'), ('(ii-lag)', 'Misaligned editing'), ('(ii)', 'Delay-rule editing')]}


def mean_sd(xs):
    m = sum(xs) / len(xs)
    return m, math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def table_s6():
    f = 'supplement/all_arms_summary.csv'
    head = ['Backbone', 'Variant'] + [f'{t} {c}' for _, t in TEST for c in ('High', 'Low', 'All')]
    body = []
    for b, bn in BACKBONES:
        for arm, label in S6[b]:
            r = [bn, label]
            for ds, t in TEST:
                if arm in ('(ii-M)', '(ii-D)'):
                    rel = 'a12/eval/A12_FPm/arm_seeds.csv'
                    got = [(i, x) for i, x in rows(rel) if x['dataset'] == ds and x['experiment'] == 'E2' and x['arm'] == arm
                           and x['seed'] in ('20261131', '20261132', '20261133')]
                    assert len(got) == 3, (arm, ds)
                    for col, cn in (('MAE_high', 'High'), ('MAE_low', 'Low'), ('MAE_all', 'All')):
                        m, sd = mean_sd([float(x[col]) for _, x in got])
                        src = (rel, f'{got[0][0]}-{got[-1][0]}')
                        s = cell('S6', f'{bn} {label}', f'{t} {cn}', num(m, 2), src, value=m)
                        if cn == 'High':
                            s += ' ± ' + cell('S6', f'{bn} {label}', f'{t} High SD', num(sd, 2), src, value=sd)
                        r.append(s)
                    continue
                for col, cn in (('MAE_high_mean', 'High'), ('MAE_low_mean', 'Low'), ('MAE_all_mean', 'All')):
                    x, src = val(f, col, test_set=ds, backbone=b, arm=arm)
                    s = cell('S6', f'{bn} {label}', f'{t} {cn}', num(x, 2), src, value=x)
                    if cn == 'High':
                        sd, src2 = val(f, 'MAE_high_sd', test_set=ds, backbone=b, arm=arm)
                        s += ' ± ' + cell('S6', f'{bn} {label}', f'{t} High SD', num(sd, 2), src2, value=sd)
                    r.append(s)
            body.append(r)
    md('table_S6', head, body)


def main():
    for fn in (table1, table2, table3, table4, table_s1, table_s2, table_s3, table_s5, table_s6):
        fn()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, text in TABLES.items():
        (OUT / f'{name}.md').write_text(text)
    with open(OUT / 'cells.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(CELLS[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(CELLS)
    print(f'{len(TABLES)} tables, {len(CELLS)} cells -> {OUT}')


if __name__ == '__main__':
    main()
