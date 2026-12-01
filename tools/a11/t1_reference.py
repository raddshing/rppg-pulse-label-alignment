"""OPS2 7.22b A.3 reference for the HR-readout and edge-hold checks: the existing arms' generator records (manifests only).
Per pool and list: items whose 300-frame context HR (achieved_context_HR of the generator, HAR) of (i) equals that of
(i-pc), and items with edge-hold samples per arm. UBFC B1: cache/b1_719/pools/<b>_{i,i-pc,i-simple}_all_manifest.csv;
PURE first pool: cache/pools_i/<b>_i_d_all_manifest.csv ((i) value achieved_context_HR, (i-pc) achieved_context_HR_new);
PURE second pool: cache/pools_p2/<b>_p2_{i,i-pc}_manifest.csv (achieved_context_HR_new).
Writes outputs/722/A/t1_reference_i_vs_pc.csv (refuses to overwrite)."""
import csv
import sys
from pathlib import Path

W = Path(__file__).resolve().parents[2]
OUT = W / 'outputs' / '722' / 'A' / 't1_reference_i_vs_pc.csv'


def rd(p):
    return [r for r in csv.DictReader(open(W / p, newline='')) if r.get('generation_excluded', 'False') != 'True']


def key(r):
    return r['chunk_id'], r['augmentation_index']


def main():
    if OUT.exists():
        sys.exit('exists')
    rows = []
    for b, lname in (('PhysNet', 'PhysNet'), ('RhythmFormer', 'RhythmFormer/FactorizePhys')):
        i, pc = rd(f'cache/b1_719/pools/{b}_i_all_manifest.csv'), rd(f'cache/b1_719/pools/{b}_i-pc_all_manifest.csv')
        m = {key(r): r for r in i}
        rows.append(dict(corpus='UBFC', pool='B1', list=lname, items=len(pc),
                         context_HR_i_equals_ipc=sum(float(m[key(r)]['achieved_context_HR']) == float(r['achieved_context_HR']) for r in pc),
                         edge_hold_items_i=sum(int(r['edge_hold_samples']) > 0 for r in i),
                         edge_hold_items_ipc=sum(int(r['edge_hold_samples']) > 0 for r in pc)))
        d = rd(f'cache/pools_i/{b}_i_d_all_manifest.csv')
        rows.append(dict(corpus='PURE', pool='first', list=lname, items=len(d),
                         context_HR_i_equals_ipc=sum(float(r['achieved_context_HR']) == float(r['achieved_context_HR_new']) for r in d),
                         edge_hold_items_i='', edge_hold_items_ipc=sum(int(r['edge_hold_samples']) > 0 for r in d)))
        p2, p2c = rd(f'cache/pools_p2/{b}_p2_i_manifest.csv'), rd(f'cache/pools_p2/{b}_p2_i-pc_manifest.csv')
        m = {key(r): r for r in p2}
        rows.append(dict(corpus='PURE', pool='second', list=lname, items=len(p2c),
                         context_HR_i_equals_ipc=sum(float(m[key(r)]['achieved_context_HR_new']) == float(r['achieved_context_HR_new']) for r in p2c),
                         edge_hold_items_i=sum(int(r['edge_hold_samples']) > 0 for r in p2),
                         edge_hold_items_ipc=sum(int(r['edge_hold_samples']) > 0 for r in p2c)))
    for r in rows:
        r['share_equal'] = r['context_HR_i_equals_ipc'] / r['items']
    with open(OUT, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == '__main__':
    main()
