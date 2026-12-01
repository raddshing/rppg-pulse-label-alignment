"""OPS2 7.26b 2 (A12 E1): writes the U-low (i-D) labels of PhysNet and FactorizePhys. The checks of 7.26a are run again first
(tools/a12/id_labels.run: rule of 2d, zero-shift reproduction, same items, achieved phase, edge, context HR, bin property) and
the labels are written only if every check passes; storage as tools/a11/t1_labels_v2.py --write for UBFC (raw float64 label,
u8_store.save_array; manifest = the (i-pc) row with the new label path and its model-label SHA-256, columns as A11).
Writes cache/a12/pools/UBFC_B1/<backbone>/iD/<recording>/c<c>_k<k>_rawlabel_iD.npy, the training manifests
cache/a12/pools/UBFC_B1_<backbone>_iD_manifest.csv and outputs/726b/e1_label_checks.csv (all refuse to overwrite).
Usage (main environment): e1_labels.py BACKBONE [...]   (PhysNet, FPm)
"""
import csv
import sys
from pathlib import Path

W = Path(__file__).resolve().parents[2]  # repository root
sys.path.insert(0, str(W / 'tools' / 'a11'))
sys.path.insert(0, str(W / 'tools' / 'a12'))
import id_labels as IL  # noqa: E402
import t1_labels as L1  # noqa: E402
import t1_design as T  # noqa: E402

POOLS = W / 'cache' / 'a12' / 'pools'
OUT = W / 'outputs' / '726b'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for b in sys.argv[1:]:
        assert b in ('PhysNet', 'FPm'), b
        mp = POOLS / f'UBFC_B1_{b}_iD_manifest.csv'
        assert not mp.exists(), mp
        rec, items = IL.run(b, 'iD', keep=True)
        print(rec, flush=True)
        p = OUT / 'e1_label_checks.csv'
        new = not p.exists()
        with p.open('a', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rec), lineterminator='\n')
            if new:
                w.writeheader()
            w.writerow(rec)
        assert rec['all_passed'], f'{b}: checks not passed; nothing written'
        rows = []
        for x in items:
            r = x['r']
            nb, ny = L1.stored('UBFC', 'B1', b, x['raw'], x['length'])
            folder = POOLS / 'UBFC_B1' / b / 'iD' / r['recording_id']
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"c{r['chunk_order']}_k{r['augmentation_index']}_rawlabel_iD.npy"
            assert not path.exists(), path
            path.write_bytes(nb)
            rows.append(dict(r, **{'ops2_rawlabel_path': str(path), 'ops2_label_sha256': L1.sha(L1.npy_bytes(ny)), 'arm': '(i-D)',
                                   'mode': 'iD', 'label_shift_source_frames_new': x['shift'], 'a11_cycles': x['cyc'],
                                   'a11_design_phase_deg': x['design'], 'a11_one_cycle_swap': x['swapped'],
                                   'edge_hold_samples': x['held'], 'edge_hold_max_frames': x['out'], 'achieved_context_HR': x['ach'],
                                   'a11_label_file_sha256': L1.sha(nb)}))
        T.write(mp, rows)
        print(b, 'written', len(rows), mp, flush=True)


if __name__ == '__main__':
    main()
