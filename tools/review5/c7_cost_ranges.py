"""OPS2 7.22 C.7 (stored outputs only): range of the pool-generation time ratio (ii-pc)/(i-simple) per training corpus, from the
7.19 B5 table (outputs/719/B/5/ratios_iipc_over_isimple.csv, published as results/review4_reaggregation/generation_cost/):
per measure, the minimum and maximum over the backbones with a value, and which backbones they are.
Writes outputs/722/C/c7_cost_ranges.csv (refuses to overwrite)."""
import sys
from pathlib import Path

import pandas as pd

W = Path(__file__).resolve().parents[2]
OUT = W / 'outputs' / '722' / 'C' / 'c7_cost_ranges.csv'


def main():
    if OUT.exists():
        sys.exit('exists')
    d = pd.read_csv(W / 'outputs' / '719' / 'B' / '5' / 'ratios_iipc_over_isimple.csv')
    rows = []
    for corpus in ('PURE', 'UBFC-rPPG'):
        q = d[d.corpus.eq(corpus)]
        for m in ('manifest_time_ratio_median', 'manifest_time_ratio_mean', 'run_time_ratio', 'october_CPU_seconds_ratio_median',
                  'bytes_ratio_median'):
            v = q[['backbone', m]].dropna()
            if len(v):
                rows.append(dict(corpus=corpus, measure=m, backbones=len(v), minimum=v[m].min(),
                                 minimum_backbone=v.loc[v[m].idxmin(), 'backbone'], maximum=v[m].max(),
                                 maximum_backbone=v.loc[v[m].idxmax(), 'backbone']))
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(pd.DataFrame(rows).to_string())


if __name__ == '__main__':
    main()
