"""OPS2 7.22 C.1 (stored outputs only; no training or inference; post hoc, after the fifth review, no tiers): B1 direct
contrasts against the recorded-high-HR reference arm.

  (i-simple, U-low) - (0, U-full-m)   and   (i-pc, U-low) - (0, U-full-m)
on the A10 test sets (MMPD-B Q*, MCD-rPPG test half, VIPL-HR primary set), per backbone. The A10 evaluation code is
imported unchanged (tools/a9_eval/b1_groups.py: frames, AB.sel, AB.execute; tools/analysis_704.py job_contrast: windows
valid for both arms, crossed subject x seed bootstrap, B = 10,000, default_rng(20261110), seeds 20261131-33 paired by
index, also between U-low and U-full-m runs); only the two pairs are new. Metrics kept: MAE high/low/all, high-HR hit
rate, mean signed error high/low (prediction - reference), high-HR Spearman rank correlation.
Writes outputs/722/C/c1_b1_direct.csv (refuses to overwrite). Usage (main environment): c1_b1_direct.py [WORKERS]
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'a9_eval'))
import b1_groups as G  # noqa: E402
from a9_e2e3 import A, AB, CONF, pd  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / 'outputs' / '722' / 'C' / 'c1_b1_direct.csv'
PAIRS = [('(i-simple, U-low)-(0, U-full-m)', '(i-simple-b1low)', '(0-b1fullm)'),
         ('(i-pc, U-low)-(0, U-full-m)', '(i-pc-b1low)', '(0-b1fullm)')]
KEEP = ['MAE_high', 'MAE_low', 'MAE_all', 'hit_high', 'signed_error_high', 'signed_error_low', 'spearman_high']


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    if OUT.exists():
        sys.exit(f'{OUT} exists')
    OUT.parent.mkdir(parents=True, exist_ok=True)
    A.setup()
    t0 = time.time()
    rows = []
    for g in G.GROUPS:
        fr, _ = G.frames(g)
        bb = G.BB[g]
        jobs = []
        for ds, f in fr.items():
            base = dict(dataset=G.NAMES[ds], experiment='B1', backbone=bb)
            for name, a, c in PAIRS:
                ga, gc = AB.sel(f, bb, a, CONF), AB.sel(f, bb, c, CONF)
                assert ga is not None and gc is not None, (g, ds, name)
                jobs.append(('contrast', CONF, (dict(base, name=name, contrast=f'{a}-{c}'), ga, gc, 10000)))
        res = AB.execute(jobs, workers, f'c1 {g}')
        rows += [r for r in res['contrast'] if r['metric'] in KEEP]
        print(g, 'done', round(time.time() - t0), flush=True)
    df = pd.DataFrame(rows)
    df['metric'] = pd.Categorical(df.metric, KEEP, ordered=True)
    df = df.sort_values(['dataset', 'backbone', 'name', 'metric'])
    df.to_csv(OUT, index=False)
    print(df.to_string(), flush=True)


if __name__ == '__main__':
    main()
