"""OPS2 7.23f item 1: RhythmFormer PURE-side contrasts with three seeds (20261131-33), the registered reading of A11 item 7
("six seeds, three for RhythmFormer on PURE"). tools/a11/t1_eval.py is imported unchanged; only the seed rule of RhythmFormer
is set to three seeds for every PURE-side contrast (seeds_for), and the outputs go to a new folder.

Recomputed (stored predictions only, same code and bootstrap settings, B = 10,000, default_rng(20261110)):
  (i)-(i-pc) PURE, RhythmFormer                                    -> contrasts.csv, descriptions.csv (item 8a/8b)
  [(i-R)-(i-pc)]UBFC - [(i)-(i-pc)]PURE, RhythmFormer (UBFC seeds 20261131-33 paired by number)
                                                                   -> interactions.csv, sentences.csv (item 8g)
  output phase of (i)-(i-pc) PURE, RhythmFormer (items 7e, 8h)     -> phase/output_phase.csv
Path check (same wrapper, computations already made with three seeds in the 4th report, compared with the stored files):
  (i)-(i-M) PURE, [(i-M)-(i-pc)]UBFC - [(i-M)-(i-pc)]PURE, output phase of (i-M)-(i-pc) PURE  -> check.csv
Commands (main environment): analyze | phase | check
Outputs: outputs/723/A/t1_eval_rf3/T1_RhythmFormer/ (new folder).
"""
import argparse
import json
import sys
import time

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
import t1_eval as T  # noqa: E402
from t1_eval import AB, np, pd  # noqa: E402

G = 'T1_RhythmFormer'
BBN = T.BB[G]
OUT = T.W / 'outputs' / '723' / 'A' / 't1_eval_rf3'
OUT4 = T.OUT   # the 4th report (outputs/723/A/t1_eval)
T.OUT = OUT    # cmd_phase writes OUT / G / 'phase'
T.seeds_for = lambda bb, arms: T.S3_ if bb == 'RhythmFormer' and any(a in (T.PI, T.PP, T.PM) for a in arms) else T.S6
NEW_PAIR = [p for p in T.PAIRS if p[0] == '(i)-(i-pc) PURE']
NEW_INTER = [x for x in T.INTER if x[0].startswith('[(i-R)')]
NEW_PHASE = [p for p in T.PHASE_PAIRS if p[0] == '(i)-(i-pc) PURE']
CHK_PAIR = [p for p in T.PAIRS if p[0] == '(i)-(i-M) PURE']
CHK_INTER = [x for x in T.INTER if x[0].startswith('[(i-M)')]
CHK_PHASE = [p for p in T.PHASE_PAIRS if p[0] == '(i-M)-(i-pc) PURE']


def jobs_for(fr, pairs, inters, b):
    jobs = []
    for ds, f in fr.items():
        base = dict(dataset=T.NAMES[ds], experiment='T1', backbone=BBN)
        for name, corpus, a, c in pairs:
            s = T.seeds_for(BBN, [a, c])
            ga, gc = AB.sel(f, BBN, a, s), AB.sel(f, BBN, c, s)
            assert ga is not None and gc is not None, (ds, name)
            jobs.append(('contrast', s, (dict(base, corpus=corpus, name=name, contrast=f'{a}-{c}', seeds=len(s)), ga, gc, b)))
        for name, arms in inters:
            s = T.seeds_for(BBN, arms)
            parts = [AB.sel(f, BBN, x, s) for x in arms]
            assert all(p is not None for p in parts), (ds, name)
            jobs.append(('interaction', s, (dict(base, name=name, arms=' | '.join(arms), seeds=len(s)), parts, b)))
    return jobs


def g8(r):
    return ('the cost was larger with PURE training' if r.ci_hi < 0 else 'larger with UBFC-rPPG training' if r.ci_lo > 0
            else 'no difference between the training regimes was established')


def cmd_analyze(workers, b, check):
    T.A.setup()
    t0 = time.time()
    out = OUT / G / ('check' if check else '')
    if (out / ('contrasts.csv')).exists():
        sys.exit(f'{out} has results; move them aside first')
    fr = T.frames(G)
    jobs = jobs_for(fr, CHK_PAIR if check else NEW_PAIR, CHK_INTER if check else NEW_INTER, b)
    res = AB.execute(jobs, workers, f'rf3 {"check" if check else "new"}')
    out.mkdir(parents=True, exist_ok=True)
    con, inter = pd.DataFrame(res['contrast']), pd.DataFrame(res['interaction'])
    con.to_csv(out / 'contrasts.csv', index=False)
    inter.to_csv(out / 'interactions.csv', index=False)
    rows = [dict(dataset=ds, backbone=BBN, name=name, **T.cell(r)) for (ds, name), r in con.groupby(['dataset', 'name'])]
    pd.DataFrame(rows).to_csv(out / 'descriptions.csv', index=False)
    sent = [dict(item='8g', backbone=BBN, corpus=r.dataset, sentence=f'{r.name}: {g8(r)}')
            for r in inter[inter.metric.eq('MAE_high')].itertuples()]
    pd.DataFrame(sent).to_csv(out / 'sentences.csv', index=False)
    info = dict(group=G, seeds=T.S3_, seconds=time.time() - t0, jobs=len(jobs), b=b, check=check)
    print(json.dumps(info, default=str), flush=True)


def cmd_phase(check):
    T.PHASE_PAIRS = CHK_PHASE if check else NEW_PHASE
    if check:
        T.OUT = OUT / 'check_phase'
    T.cmd_phase(G)


def cmd_check():
    """Path check: the three-seed computations of the 4th report, recomputed through this wrapper, against the stored files."""
    rows = []
    c4 = pd.read_csv(OUT4 / G / 'contrasts.csv')
    i4 = pd.read_csv(OUT4 / G / 'interactions.csv')
    p4 = pd.read_csv(OUT4 / G / 'phase' / 'output_phase.csv')
    cn = pd.read_csv(OUT / G / 'check' / 'contrasts.csv')
    inn = pd.read_csv(OUT / G / 'check' / 'interactions.csv')
    pn = pd.read_csv(OUT / 'check_phase' / G / 'phase' / 'output_phase.csv')
    for what, old, new, keys in (('contrast', c4[c4.name.isin([p[0] for p in CHK_PAIR])], cn, ['dataset', 'name', 'metric']),
                                 ('interaction', i4[i4.name.isin([x[0] for x in CHK_INTER])], inn, ['dataset', 'name', 'metric']),
                                 ('phase', p4[p4.contrast.isin([p[0] for p in CHK_PHASE])], pn, ['dataset', 'contrast', 'band'])):
        m = old.merge(new, on=keys, suffixes=('_old', '_new'), how='outer', indicator=True)
        num = [c for c in old.columns if c not in keys and pd.api.types.is_numeric_dtype(old[c])]
        diff = 0.0
        for c in num:
            a, b = m[c + '_old'].to_numpy(float), m[c + '_new'].to_numpy(float)
            both = np.isfinite(a) & np.isfinite(b)
            assert (np.isfinite(a) == np.isfinite(b)).all(), (what, c)
            diff = max(diff, float(np.max(np.abs(a[both] - b[both]))) if both.any() else 0.0)
        rows.append(dict(part=what, rows_old=len(old), rows_new=len(new), matched=int(m._merge.eq('both').sum()),
                         max_abs_difference=diff))
    r = pd.DataFrame(rows)
    r.to_csv(OUT / G / 'check.csv', index=False)
    print(r.to_string(), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['analyze', 'phase', 'check'])
    ap.add_argument('--path-check', action='store_true')
    ap.add_argument('--workers', type=int, default=2), ap.add_argument('--b', type=int, default=10000)
    a = ap.parse_args()
    if a.cmd == 'analyze':
        cmd_analyze(a.workers, a.b, a.path_check)
    elif a.cmd == 'phase':
        cmd_phase(a.path_check)
    else:
        cmd_check()


if __name__ == '__main__':
    main()
