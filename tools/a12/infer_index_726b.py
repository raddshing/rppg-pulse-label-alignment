"""OPS2 7.26b 4 (A12): manifest and checkpoint index of the A12 checkpoints of one group, for guarded inference
(tools/infer_index_709.py main, unchanged; imported). Groups (cache/train726b/<run>):
  A12E1_<backbone>  E1, UBFC-rPPG U-low (i-D), seeds 20261131-33 and 20261148-50 (A12E1_UBFC_<b>_iD_s<seed>); arm '(i-D-b1low)'.
  A12E2_FPm         E2, PURE first pool, FactorizePhys: (ii-M), (ii-D) x six seeds (arms '(ii-M)', '(ii-D)'); (ii-pc), (ii-lag)
                    x seeds 20261148-50, arms '(ii-pc-p1)' and '(ii-lag-p1)' (first pool; distinct from the second-pool keys of
                    A6 item 3 with the same arm and seeds, which this analysis does not use).
  A12_<backbone>    the inference group: A12E1_<b> and, for FPm, A12E2_FPm (one decode of each test recording).
Usage: infer_index_726b.py GROUP OUT_DIR   (b: PhysNet or FPm)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import infer_index_709 as T  # noqa: E402

C = Path(__file__).resolve().parents[2] / 'cache' / 'train726b'
S1, S2 = (20261131, 20261132, 20261133), (20261148, 20261149, 20261150)
g, out = sys.argv[1], sys.argv[2]
kind, b = g.split('_', 1)
assert kind in ('A12E1', 'A12E2', 'A12') and b in ('PhysNet', 'FPm') and not (kind == 'A12E2' and b != 'FPm'), g
plan = []
if kind in ('A12E1', 'A12'):
    plan += [(b, '(i-D-b1low)', s, C / f'A12E1_UBFC_{b}_iD_s{s}', 'A12 E1 (U-low (i-D))') for s in S1 + S2]
if kind in ('A12E2', 'A12') and b == 'FPm':
    plan += [(b, f'({a})', s, C / f'A12E2_PURE_FPm_{a}_s{s}', 'A12 E2 (PURE editing 2x2)') for a in ('ii-M', 'ii-D') for s in S1 + S2]
    plan += [(b, f'({a}-p1)', s, C / f'A12E2_PURE_FPm_{a}_s{s}', 'A12 E2 (PURE editing 2x2, first pool)') for a in ('ii-pc', 'ii-lag') for s in S2]
T.planned = lambda group: plan
sys.argv = [sys.argv[0], g, out]
T.main()
