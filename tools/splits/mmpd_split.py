"""MMPD subject split into the development split MMPD-A (11 subjects) and the test split MMPD-B (22), by skin type.

Rule (fixed before any model was trained): for each subject, the unique modal skin-type label of its recordings (stop on a
tie); stratify the subjects by that skin type (3, 4, 5, 6); start each stratum s with k_s = floor(n_s / 3) subjects in A;
until the k_s sum to 11, add one to strata in descending order of the remainder n_s mod 3, ties by ascending skin type;
within each stratum sort the subjects by the lowercase SHA-256 hex digest of the UTF-8 string 'ST1|MMPD-split|' + subject
folder name and put the first k_s in A, the others in B.

Reads only the variable skin_color of each provider .mat file (no video, no signal). Writes a CSV (subject_id, skin_type,
split) that src/st3/base.py and the evaluation read (default config/mmpd_split.csv; not part of the repository).

Usage: python tools/splits/mmpd_split.py MMPD_ROOT [OUT.csv]
"""
import csv
import hashlib
import sys
from collections import Counter, defaultdict
from pathlib import Path

SKIN_TYPES = (3, 4, 5, 6)
TARGET_A = 11


def skin_labels(root):
    from scipy.io import loadmat
    by_subject = defaultdict(list)
    for p in sorted(Path(root).glob('subject*/*.mat')):
        v = loadmat(str(p), variable_names=['skin_color'], squeeze_me=True)['skin_color']
        v = int(v.item() if hasattr(v, 'item') else v)
        if v not in SKIN_TYPES:
            raise SystemExit(f'unsupported skin type {v} in {p.parent.name}/{p.name}')
        by_subject[p.parent.name].append(v)
    return by_subject


def split(by_subject):
    modal = {}
    for s, labels in by_subject.items():
        counts = Counter(labels)
        top = max(counts.values())
        modes = [k for k, n in counts.items() if n == top]
        if len(modes) != 1:
            raise SystemExit(f'modal skin-type tie for {s}: {dict(counts)}')
        modal[s] = modes[0]
    strata = {k: sorted((s for s in modal if modal[s] == k),
                        key=lambda s: hashlib.sha256(('ST1|MMPD-split|' + s).encode('utf-8')).hexdigest()) for k in SKIN_TYPES}
    n = {k: len(v) for k, v in strata.items()}
    alloc = {k: n[k] // 3 for k in SKIN_TYPES}
    for k in sorted(SKIN_TYPES, key=lambda k: (-(n[k] % 3), k)):
        if sum(alloc.values()) >= TARGET_A:
            break
        if n[k] % 3:
            alloc[k] += 1
    if sum(alloc.values()) != TARGET_A:
        raise SystemExit('the allocation rule does not give 11 subjects')
    rows = []
    for k in SKIN_TYPES:
        for i, s in enumerate(strata[k]):
            rows.append(dict(subject_id=s, skin_type=k, split='A' if i < alloc[k] else 'B'))
    return sorted(rows, key=lambda r: int(r['subject_id'][len('subject'):]))


def main():
    root = sys.argv[1]
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parents[2] / 'config' / 'mmpd_split.csv'
    rows = split(skin_labels(root))
    if len(rows) != 33:
        raise SystemExit(f'expected 33 subjects, found {len(rows)}')
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['subject_id', 'skin_type', 'split'], lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    print(f"{out}: A {sum(r['split'] == 'A' for r in rows)}, B {sum(r['split'] == 'B' for r in rows)}")


if __name__ == '__main__':
    main()
