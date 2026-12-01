"""OPS2 7.25d 3: counts of the confirmatory windows per metadata value (post hoc descriptive counts that publish the values
first given in the 7.25c report; stored window lists and dataset metadata only, no inference). The windows and the reading
of the metadata are those of tools/review7/postexercise_overlap.py (7.25c), imported unchanged: confirmatory windows of the
45 confirmatory keys (HAR), MMPD-B the 'motion' variable of each .mat file, MCD-rPPG the session state, VIPL-HR the scene
folder. Per test set and value: recordings, windows, high-HR windows (reference HR >= 100 bpm), their share of the test set's
high-HR windows, and the subjects of those high-HR windows.
Check: recordings, windows and high-HR windows equal the per-value table of 7.25c (outputs/725c/metadata_values.csv); any
difference stops before writing.
Writes outputs/725d/postexercise_overlap_by_value.csv (refuses to overwrite). Usage (main environment): postexercise_by_value.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import postexercise_overlap as PO  # noqa: E402  (7.25c, unchanged)

W = PO.W
OUT = W / 'outputs' / '725d' / 'postexercise_overlap_by_value.csv'
STORED = W / 'outputs' / '725c' / 'metadata_values.csv'


def main():
    if OUT.exists():
        sys.exit(f'{OUT} exists')
    PO.T.A.setup()
    fr = PO.T.frames('T1_PhysNet')
    mcd = None
    rows = []
    for ds_key, f in fr.items():
        ds = PO.T.NAMES[ds_key]
        w = PO.confirmatory_windows(f)
        assert (len(w), int((w.reference_HR >= 100).sum())) == PO.EXPECTED[ds][:2], ds
        recs = sorted(w.recording_id.unique())
        field = PO.POST[ds][0]
        if ds == 'MMPD-B':
            cond = {r: PO.mmpd_motion(r) for r in recs}
        elif ds == 'MCD-rPPG test':
            root = PO.T.A.PARTS['test']['root'] / 'stage1' / 'MCD'
            ref = pd.read_csv(root / 'references.csv', usecols=['recording_id', 'state'], dtype=str).drop_duplicates()
            assert ref.recording_id.is_unique
            mcd = dict(zip(ref.recording_id, ref.state))
            cond = {r: str(mcd.get(r, 'NOT IN THE WINDOW LIST')) for r in recs}
        else:
            cond = {r: PO.vipl_scene(r) for r in recs}
        w = w.assign(value=w.recording_id.map(cond))
        n_high = int((w.reference_HR >= 100).sum())
        for v, g in w.groupby('value'):
            h = g[g.reference_HR >= 100]
            rows.append(dict(dataset=ds, metadata_field=field, value=v, recordings=g.recording_id.nunique(), windows=len(g),
                             windows_high=len(h), share_of_high_windows=len(h) / n_high, subjects_high=h.subject_id.nunique()))
    out = pd.DataFrame(rows)
    st = pd.read_csv(STORED)
    m = out.merge(st, on=['dataset', 'metadata_field', 'value'], how='outer', suffixes=('', '_725c'), indicator=True)
    same = (m._merge.eq('both').all() and (m.recordings == m.recordings_725c).all() and (m.windows == m.windows_725c).all()
            and (m.windows_high == m.windows_high_725c).all())
    if not same:
        print(m.to_string())
        sys.exit('values differ from the 7.25c table; nothing written')
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(out.to_string())
    print('equal to the 7.25c table:', same, 'rows', len(out))


if __name__ == '__main__':
    main()
