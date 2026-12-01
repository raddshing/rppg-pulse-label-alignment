"""OPS2 7.23 (A11 items 6-8 and 10; T-1): evaluation of the T-1 groups T1_PhysNet, T1_FPm and T1_RhythmFormer, run only after
the SHA-256 lists of their prediction files are committed. The A9/A10 evaluation code is imported unchanged
(tools/a9_eval/a9_e2e3.py: VIPL-HR readouts of eval5/vipl_c.py and the VIPL-HR frame; tools/analysis_704b.py: step (b) of the
test run, loading, execute; tools/analysis_704.py job_arm / job_contrast / job_interaction: M1-M3 of the test run and the
high-HR hit rate; crossed subject x seed bootstrap of b1/boot.py, B = 10,000, default_rng(20261110)). Test sets as for A10:
MMPD-B (Q*), MCD-rPPG test half (draft rule), VIPL-HR primary set (HAR).

Checkpoints (seeds paired by index; six seeds 20261131-33 and 20261148-50, three (20261131-33) where RhythmFormer PURE (i-M)
enters):
  UBFC-rPPG (U-low): (i-R-b1low), (i-M-b1low) (A11, cache/infer723/T1_<b>), (i-pc-b1low) (seeds 20261131-33 from A10,
    cache/infer720/B1_<b>; 20261148-50 from A11);
  PURE: (i), (i-pc) (confirmatory seeds 20261131-33 and second-pool seeds 20261148-50 of A6 item 3, stored predictions of the
    test run and of A6/A9), (i-M) (A11).
Contrasts (item 7, the A - B of each):
  a/b UBFC-rPPG: (i-R)-(i-pc), (i-M)-(i-pc), (i-R)-(i-M);  PURE: (i-M)-(i-pc), (i)-(i-M), and (i)-(i-pc) (= -C3, beside them);
  c   between corpora (job_interaction: the two differences and their difference within each bootstrap replicate, on the
      same resampled test subjects and seeds, windows valid for every key of the four arms):
      [(i-R)-(i-pc)]UBFC - [(i)-(i-pc)]PURE and [(i-M)-(i-pc)]UBFC - [(i-M)-(i-pc)]PURE.
Descriptions (item 8a-g, fixed texts) per backbone and test set from the 95% intervals; (i-R)-(i-pc) classes for PhysNet and
FactorizePhys with the half-PURE-cost margins of item 8c; summary sentences of items 8d-8g.
The output phase of item 7e (command phase): per test set, contrast and band (100-120, 120-140 bpm), the windows of reference
HR 100-140 bpm that both runs (same seed) read within 3.515625 bpm; the stored waveform of each run in the window, prepared as
for the readout (grid._prepare, HAR), mean removed, Hann window, DFT at the reference frequency (as item 4d); the phase of the
first run relative to the second; circular mean and resultant length over windows and seed pairs, beside the circular mean
of the imposed phase error of the training items (cache/a11/plan, targets in the band) and the item 8h description.
Commands (main environment): vipl_readouts GROUP | test_check GROUP | analyze GROUP | phase GROUP | summary
Outputs: outputs/723/A/t1_eval/<GROUP>/{arms,contrasts,interactions,descriptions}.csv and outputs/723/A/t1_eval/summary/;
server-only readouts and step (b) outputs in cache/a11/t1_eval/<GROUP>/ (new folders).
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'a9_eval'))
import a9_e2e3 as E  # noqa: E402
from a9_e2e3 import A, AB, C, np, pd, W  # noqa: E402

I720, I723 = W / 'cache' / 'infer720', W / 'cache' / 'infer723'
SRV = W / 'cache' / 'a11' / 't1_eval'
OUT = W / 'outputs' / '723' / 'A' / 't1_eval'
GROUPS = ('T1_PhysNet', 'T1_FPm', 'T1_RhythmFormer')
BB = {'T1_PhysNet': 'PhysNet', 'T1_FPm': 'FactorizePhys (matched)', 'T1_RhythmFormer': 'RhythmFormer'}
B1 = {'T1_PhysNet': 'B1_PhysNet', 'T1_FPm': 'B1_FPm', 'T1_RhythmFormer': 'B1_RhythmFormer'}
S6 = [20261131, 20261132, 20261133, 20261148, 20261149, 20261150]
S3_ = [20261131, 20261132, 20261133]
NAMES = {'MMPD': 'MMPD-B', 'MCD': 'MCD-rPPG test', 'VIPL': 'VIPL-HR'}
UR, UM, UP = '(i-R-b1low)', '(i-M-b1low)', '(i-pc-b1low)'
PI, PP, PM = '(i)', '(i-pc)', '(i-M)'
ARMS = [('UBFC-rPPG', UR), ('UBFC-rPPG', UM), ('UBFC-rPPG', UP), ('PURE', PI), ('PURE', PP), ('PURE', PM)]
# name, corpus, a, c
PAIRS = [('(i-R)-(i-pc) UBFC', 'UBFC-rPPG', UR, UP), ('(i-M)-(i-pc) UBFC', 'UBFC-rPPG', UM, UP), ('(i-R)-(i-M) UBFC', 'UBFC-rPPG', UR, UM),
         ('(i-M)-(i-pc) PURE', 'PURE', PM, PP), ('(i)-(i-M) PURE', 'PURE', PI, PM), ('(i)-(i-pc) PURE', 'PURE', PI, PP)]
INTER = [('[(i-R)-(i-pc)]UBFC - [(i)-(i-pc)]PURE', (UR, UP, PI, PP)), ('[(i-M)-(i-pc)]UBFC - [(i-M)-(i-pc)]PURE', (UM, UP, PM, PP))]
HALF = {'PhysNet': {'MMPD-B': 5.71 / 2, 'MCD-rPPG test': 7.70 / 2, 'VIPL-HR': 2.76 / 2},
        'FactorizePhys (matched)': {'MMPD-B': 2.74 / 2, 'MCD-rPPG test': 1.56 / 2, 'VIPL-HR': 1.51 / 2}}
SHORT = {'PhysNet': 'PhysNet', 'FactorizePhys (matched)': 'FactorizePhys', 'RhythmFormer': 'RhythmFormer'}


def seeds_for(bb, arms):
    return S3_ if bb == 'RhythmFormer' and PM in arms else S6


def folders_for(g):
    def f(part, ds):
        pas = {'MMPD': 'MMPD_B', 'MCD': 'MCD_test'}[ds]
        return AB_default(part, ds) + [I720 / B1[g] / pas, I723 / g / pas]
    return f


AB_default = AB.stage2_folders


def cmd_test_check(g, workers):
    AB.CHECK = SRV / g / 'test_check'
    AB.stage2_folders = folders_for(g)
    AB.cmd_check('test', workers)


def frames(g):
    old, _, _, _ = C.vipl_frame()
    parts = [old]
    for rdir in (E.CACHE / 'vipl', E.CACHE / B1[g] / 'vipl', SRV / g / 'vipl'):
        d, _ = E.vipl_new_frame(rdir)
        parts.append(d)
    vipl = pd.concat(parts, ignore_index=True)
    out = {'VIPL': C.SA.restrict(vipl.pipe(C.primary)).drop_duplicates(['key', 'window_id', 'layer'])}
    AB.CHECK = SRV / g / 'test_check'
    AB.stage2_folders = folders_for(g)
    for ds in ('MMPD', 'MCD'):
        out[ds] = AB.load('test', ds)[0]
    return out


def iv(r, m):
    x = r[r.metric.eq(m)]
    return (float(x.ci_lo.iloc[0]), float(x.ci_hi.iloc[0])) if len(x) else (np.nan, np.nan)


def cell(r):
    """Item 8a/8b for one cell (rows of one contrast, backbone and test set)."""
    mlo, mhi = iv(r, 'MAE_high')
    hlo, hhi = iv(r, 'hit_high')
    slo, shi = iv(r, 'signed_error_high')
    above = lambda lo: lo > 0  # noqa: E731
    below = lambda hi: hi < 0  # noqa: E731
    incl = lambda lo, hi: not (lo > 0 or hi < 0)  # noqa: E731
    cost = above(mlo) or (below(hhi) and above(slo))
    benefit = below(mhi) and not below(hhi)
    if above(mlo) and below(hhi):
        form = 'reading damage'
    elif above(mlo) and incl(hlo, hhi) and below(shi):
        form = 'cost of a lowered level'
    elif not above(mlo) and below(hhi) and above(slo):
        form = 'reading damage masked by a raised level'
    elif below(mhi) and incl(hlo, hhi) and above(slo):
        form = 'raised level (not a high-HR cost; judged by the all-window MAE)'
    else:
        tri = lambda lo, hi: 'above 0' if lo > 0 else 'below 0' if hi < 0 else 'includes 0'  # noqa: E731
        form = f'MAE {tri(mlo, mhi)}, hit rate {tri(hlo, hhi)}, signed error {tri(slo, shi)}'
    alo, ahi = iv(r, 'MAE_all')
    return dict(high_HR_cost=cost, high_HR_benefit=benefit, form=form, all_MAE_above_0=alo > 0, MAE_high_ci_hi=mhi)


def cmd_analyze(g, workers, b):
    A.setup()
    t0 = time.time()
    out = OUT / g
    if out.exists():
        sys.exit(f'{out} exists; move it aside first')
    fr = frames(g)
    bb = BB[g]
    jobs = []
    for ds, f in fr.items():
        base = dict(dataset=NAMES[ds], experiment='T1', backbone=bb)
        for corpus, arm in ARMS:
            s = seeds_for(bb, [arm])
            gg = AB.sel(f, bb, arm, s)
            assert gg is not None, (ds, bb, arm)
            jobs.append(('arm', s, (dict(base, corpus=corpus, arm=arm, seeds=len(s)), gg, b)))
        for name, corpus, a, c in PAIRS:
            s = seeds_for(bb, [a, c])
            ga, gc = AB.sel(f, bb, a, s), AB.sel(f, bb, c, s)
            jobs.append(('contrast', s, (dict(base, corpus=corpus, name=name, contrast=f'{a}-{c}', seeds=len(s)), ga, gc, b)))
        for name, arms in INTER:
            s = seeds_for(bb, arms)
            parts = [AB.sel(f, bb, x, s) for x in arms]
            jobs.append(('interaction', s, (dict(base, name=name, arms=' | '.join(arms), seeds=len(s)), parts, b)))
    print('jobs', len(jobs), round(time.time() - t0), flush=True)
    res = AB.execute(jobs, workers, f't1 {g}')
    out.mkdir(parents=True)
    for kind in ('arm', 'contrast', 'interaction'):
        pd.DataFrame(res[kind]).to_csv(out / f'{kind}s.csv', index=False)
    con = pd.DataFrame(res['contrast'])
    rows = []
    for (ds, name), r in con.groupby(['dataset', 'name']):
        rows.append(dict(dataset=ds, backbone=bb, name=name, **cell(r)))
    pd.DataFrame(rows).to_csv(out / 'descriptions.csv', index=False)
    info = dict(group=g, seconds=time.time() - t0, jobs=len(jobs), b=b)
    (out / 'run_info.json').write_text(json.dumps(info, indent=1, default=str))
    print(json.dumps(info, default=str), flush=True)


def cmd_summary():
    out = OUT / 'summary'
    if out.exists():
        sys.exit(f'{out} exists; move it aside first')
    desc = pd.concat([pd.read_csv(OUT / g / 'descriptions.csv') for g in GROUPS], ignore_index=True)
    con = pd.concat([pd.read_csv(OUT / g / 'contrasts.csv') for g in GROUPS], ignore_index=True)
    inter = pd.concat([pd.read_csv(OUT / g / 'interactions.csv') for g in GROUPS], ignore_index=True)
    sets = ['MMPD-B', 'MCD-rPPG test', 'VIPL-HR']
    sent, classes = [], []
    for bb in ('PhysNet', 'FactorizePhys (matched)', 'RhythmFormer'):
        d = desc[desc.backbone.eq(bb) & desc.name.eq('(i-R)-(i-pc) UBFC')].set_index('dataset')
        k_cost, k_ben = int(d.high_HR_cost.sum()), int(d.high_HR_benefit.sum())
        k_all = int(d.all_MAE_above_0.sum())
        excl = [s for s in sets if bb in HALF and d.loc[s, 'MAE_high_ci_hi'] < HALF[bb][s]]
        if bb == 'RhythmFormer':
            cls = 'no class (item 8c)'
        elif k_cost >= 2 and k_ben == 0:
            cls = 'cost reproduced'
        elif k_all >= 2:
            cls = 'cost of another form'
        elif len(excl) >= 2:
            cls = 'no cost'
        else:
            cls = 'undetermined'
        classes.append(dict(backbone=bb, cls=cls, sets_with_high_HR_cost=k_cost, sets_with_high_HR_benefit=k_ben,
                            sets_with_all_MAE_above_0=k_all, sets_excluding_half_PURE_cost=', '.join(excl)))
        n = SHORT[bb]
        text = {'cost reproduced': f'Imposing the recording-level phase errors of PURE on UBFC-rPPG resampling raised the high-HR error of {n} on {k_cost} of three test sets.',
                'cost of another form': f'Imposing the recording-level phase errors of PURE on UBFC-rPPG resampling raised the all-window error of {n} on {k_all} of three test sets without a high-HR cost.',
                'no cost': f'Transplanting the magnitude and between-recording dispersion of the phase errors of PURE to the high targets of UBFC-rPPG did not reproduce the cost for {n}; costs of half the PURE size or more were excluded on {", ".join(excl)}.',
                'undetermined': f'Whether the phase errors of PURE raise the high-HR error of {n} on UBFC-rPPG remained undetermined.'}
        if cls in text:
            sent.append(dict(item='8d', backbone=bb, corpus='UBFC-rPPG', sentence=text[cls]))
        for corpus, name in (('UBFC-rPPG', '(i-M)-(i-pc) UBFC'), ('PURE', '(i-M)-(i-pc) PURE')):
            x = desc[desc.backbone.eq(bb) & desc.name.eq(name)]
            if int(x.high_HR_cost.sum()) >= 2 and int(x.high_HR_benefit.sum()) == 0:
                sent.append(dict(item='8e', backbone=bb, corpus=corpus, sentence=f'Under the tested training regime, a target-bin '
                                 f'representative phase was sufficient to increase the error of {n} on {corpus}.'))
            else:
                sent.append(dict(item='8e', backbone=bb, corpus=corpus, sentence='(intervals only)'))
        for corpus, name, which in (('UBFC-rPPG', '(i-R)-(i-M) UBFC', 'transplanted'), ('PURE', '(i)-(i-M) PURE', 'original')):
            x = con[con.backbone.eq(bb) & con.name.eq(name) & con.metric.eq('MAE_high')]
            up, dn = int((x.ci_lo > 0).sum()), int((x.ci_hi < 0).sum())
            s = (f'The {which} recording-level phase profile caused a larger cost than its target-bin representation for {n}' if up >= 2 else
                 f'The {which} recording-level phase profile caused a smaller cost than its target-bin representation for {n}' if dn >= 2 else
                 'no difference between the two phase conditions was established')
            sent.append(dict(item='8f', backbone=bb, corpus=corpus, sentence=s))
        for r in inter[inter.backbone.eq(bb) & inter.metric.eq('MAE_high')].itertuples():
            s = ('the cost was larger with PURE training' if r.ci_hi < 0 else 'larger with UBFC-rPPG training' if r.ci_lo > 0
                 else 'no difference between the training regimes was established')
            sent.append(dict(item='8g', backbone=bb, corpus=r.dataset, sentence=f'{r.name}: {s}'))
    out.mkdir(parents=True)
    pd.DataFrame(classes).to_csv(out / 'classes.csv', index=False)
    pd.DataFrame(sent).to_csv(out / 'summary_sentences.csv', index=False)
    desc.to_csv(out / 'descriptions_all.csv', index=False)
    print(pd.DataFrame(classes).to_string(), flush=True)


# ------------------------------------------------------------------------------------------------ output phase (item 7e)
PHASE_PAIRS = [('(i-R)-(i-pc) UBFC', 'UBFC-rPPG', UR, UP, 'iR'), ('(i-M)-(i-pc) UBFC', 'UBFC-rPPG', UM, UP, 'iM'),
               ('(i)-(i-pc) PURE', 'PURE', PI, PP, 'i'), ('(i-M)-(i-pc) PURE', 'PURE', PM, PP, 'iM')]
BANDS7E = [('100-120', 100, 120), ('120-140', 120, 140)]
FILEB = {'PhysNet': 'PhysNet', 'FactorizePhys (matched)': 'FPm', 'RhythmFormer': 'RhythmFormer'}


def circ(deg):
    z = np.exp(1j * np.deg2rad(np.asarray(deg, dtype=float)))
    m = z.mean() if len(z) else np.nan
    return (float(np.rad2deg(np.angle(m))), float(abs(m))) if len(z) else (np.nan, np.nan)


def imposed(bb, corpus, kind, seeds):
    """Phase errors (deg) of the training items of the arm against (i-pc), with their target HR (item 7e, beside)."""
    b = FILEB[bb]
    P = W / 'cache' / 'a11' / 'plan'
    M = W / 'cache' / 'a11' / 'pools'
    col = {'iR': 'phi_iR_deg', 'iM': 'mu_iM_deg', 'i': 'phi_i_deg'}[kind]
    if corpus == 'UBFC-rPPG':
        pools = [('UBFC_B1', f'UBFC_B1_{b}_iR')]
    else:
        pools = [('PURE_first', f'PURE_first_{b}_iM')] + ([('PURE_second', f'PURE_second_{b}_iM')] if max(seeds) > 20261133 else [])
    out = []
    for plan, man in pools:
        pl = pd.read_csv(P / f'item_plan_{plan}_{b}.csv')
        mp_ = M / f'{man}_manifest.csv'
        if not mp_.exists():   # RhythmFormer second pool: no (i-M) manifest; the targets of its (i) pool (same items)
            mp_ = W / 'cache' / 'pools_p2' / f'{b}_p2_i_manifest.csv'
        mf = pd.read_csv(mp_, usecols=['chunk_id', 'augmentation_index', 'pool_index', 'target_HR'])
        x = pl.merge(mf, on=['chunk_id', 'augmentation_index', 'pool_index'], how='inner', validate='one_to_one')
        assert len(x) == len(pl) == len(mf), (plan, man)
        out.append(x[['target_HR', col]].rename(columns={col: 'phi'}).assign(pool=plan))
    return pd.concat(out, ignore_index=True)


def vipl_out():
    import subprocess
    return Path(subprocess.run(['bash', '-c', f'. {W}/eval5/drive/local_paths_vipl.sh; printf %s "$VIPL_OUT"'],
                               capture_output=True, text=True).stdout)


def key_dirs(g):
    """key -> (dataset, pred folder of the key, recordings.csv of its pass)."""
    out = {}
    AB.stage2_folders = folders_for(g)
    for ds in ('MMPD', 'MCD'):
        for f in AB.stage2_folders('test', ds):
            ck = pd.read_csv(f / ds / 'checkpoints.csv')
            for k in ck.key:
                out[(ds, k)] = (f / ds / 'pred' / k, f / ds / 'recordings.csv')
    vo = vipl_out()
    for f in [vo / 'stage_b_confirmatory', vo / 'stage_b_exploratory', E.VIPL_MAIN, I720 / B1[g] / 'vipl_main', I723 / g / 'vipl_main']:
        ck = pd.read_csv(f / 'VIPL' / 'checkpoints.csv')
        for k in ck.key:
            out.setdefault(('VIPL', k), (f / 'VIPL' / 'pred' / k, f / 'VIPL' / 'recordings.csv'))
    return out


def cmd_phase(g):
    import stage3_check as SC
    SC.init(str(A.VENDOR))
    from src.eval import grid
    from src.st11x.pathways import uniform_frame_grid, complete_windows
    A.setup()
    out = OUT / g / 'phase'
    if out.exists():
        sys.exit(f'{out} exists; move it aside first')
    fr = frames(g)
    kd = key_dirs(g)
    root = A.PARTS['test']['root'] / 'stage1'
    wpos = {'MMPD': pd.read_csv(root / 'MMPD' / 'populations.csv').drop_duplicates('window_id').set_index('window_id'),
            'MCD': pd.read_csv(root / 'MCD' / 'references.csv').drop_duplicates('window_id').set_index('window_id'),
            'VIPL': pd.read_csv(C.VSA / 'references.csv').drop_duplicates('window_id').set_index('window_id')}
    bb = BB[g]
    cache, recs = {}, {}

    def segment(ds, key, wid):
        p, rf = kd[(ds, key)]
        w = wpos[ds].loc[wid]
        rid = w.recording_id
        f = p / ((rid.replace('/', '__') if ds == 'MMPD' else rid) + '.npy')
        if f not in cache:
            cache.clear()
            cache[f] = np.load(f)
        pred = cache[f]
        if ds == 'MCD':
            if rf not in recs:
                recs[rf] = pd.read_csv(rf).set_index('recording_id')
            n, span = int(recs[rf].loc[rid, 'decoded_frames']), float(recs[rf].loc[rid, 'span_seconds'])
            s = complete_windows(uniform_frame_grid(np.arange(n, dtype=np.float64) * span / (n - 1)), [float(w.start_seconds)])[0]['grid_start']
        else:
            s = 300 * int(w.window_index)
        return pred[s:s + 300]

    def ph(seg, diff, ref):
        x = np.asarray(grid._prepare(seg, diff, SC.BANDS['HAR'], 'default', 30), dtype=np.float64)
        x = x - x.mean()
        t = np.arange(len(x))
        return np.angle(np.sum(np.hanning(len(x)) * x * np.exp(-2j * np.pi * (ref / 1800.0) * t)))

    rows = []
    for ds, f in fr.items():
        f = f[f.backbone.eq(bb) & f.layer.eq('HAR')]
        for name, corpus, a, c, kind in PHASE_PAIRS:
            s = seeds_for(bb, [a, c])
            ga, gc = AB.sel(f, bb, a, s), AB.sel(f, bb, c, s)
            m = ga.merge(gc, on=['window_id', 'seed'], suffixes=('_a', '_c'))
            m = m[(m.reference_HR_a >= 100) & (m.reference_HR_a < 140)
                  & ((m.predicted_HR_a - m.reference_HR_a).abs() <= A.GRID + 1e-6) & ((m.predicted_HR_c - m.reference_HR_a).abs() <= A.GRID + 1e-6)]
            diffs = []
            for r in m.itertuples():
                pa = ph(segment(ds, r.key_a, r.window_id), r.view_a == 'PhysNet', r.reference_HR_a)
                pc = ph(segment(ds, r.key_c, r.window_id), r.view_c == 'PhysNet', r.reference_HR_a)
                diffs.append((r.reference_HR_a, r.window_id, r.seed, np.rad2deg(np.angle(np.exp(1j * (pa - pc))))))
            dd = pd.DataFrame(diffs, columns=['ref', 'window_id', 'seed', 'deg'])
            imp = imposed(bb, corpus, kind, s)
            for band, lo, hi in BANDS7E:
                x = dd[(dd.ref >= lo) & (dd.ref < hi)]
                cm, rl = circ(x.deg)
                y = imp[(imp.target_HR >= lo) & (imp.target_HR < hi)]
                im, ir = circ(y.phi)
                far = np.isfinite(im) and abs(im) >= 90
                if not far:
                    desc = '(imposed circular mean less than 90 deg from 0: values only)'
                elif np.isfinite(cm) and rl >= 0.5 and abs(np.rad2deg(np.angle(np.exp(1j * np.deg2rad(cm - im))))) <= 45:
                    desc = 'the output phase followed the imposed phase'
                elif np.isfinite(cm) and rl >= 0.5 and abs(cm) <= 45:
                    desc = 'the output phase did not follow the imposed phase'
                else:
                    desc = 'not determined'
                rows.append(dict(dataset=NAMES[ds], backbone=bb, contrast=name, seeds=len(s), band=band, pairs=len(x),
                                 windows=x.window_id.nunique(), output_circular_mean_deg=cm, output_resultant_length=rl,
                                 imposed_circular_mean_deg=im, imposed_resultant_length=ir, training_items=len(y), description=desc))
            print(ds, name, 'pairs', len(dd), flush=True)
    out.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(out / 'output_phase.csv', index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['vipl_readouts', 'test_check', 'analyze', 'phase', 'summary'])
    ap.add_argument('group', nargs='?', choices=GROUPS)
    ap.add_argument('--workers', type=int, default=2), ap.add_argument('--b', type=int, default=10000)
    a = ap.parse_args()
    if a.cmd == 'summary':
        cmd_summary()
    elif a.cmd == 'vipl_readouts':
        E.cmd_vipl_readouts(a.workers, I723 / a.group / 'vipl_main', SRV / a.group / 'vipl')
    elif a.cmd == 'test_check':
        cmd_test_check(a.group, a.workers)
    elif a.cmd == 'phase':
        cmd_phase(a.group)
    else:
        cmd_analyze(a.group, a.workers, a.b)


if __name__ == '__main__':
    main()
