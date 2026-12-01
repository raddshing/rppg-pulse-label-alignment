"""OPS2 7.23 7 (A11 items 5 and 6): manifest and checkpoint index of the A11 T-1 checkpoints of one group, for guarded
inference. Groups (cache/train723/T1_<corpus>_<backbone>_<arm>_s<seed>):
  T1U_<backbone>  UBFC-rPPG (B1 pools): (i-R) and (i-M), seeds 20261131-33 and 20261148-50; (i-pc), seeds 20261148-50 (15);
                  arm names '(i-R-b1low)', '(i-M-b1low)', '(i-pc-b1low)' (the last as the A10 (i-pc) of seeds 20261131-33).
  T1P_<backbone>  PURE: (i-M), six seeds for PhysNet and FactorizePhys, seeds 20261131-33 for RhythmFormer; arm '(i-M)'.
  T1_<backbone>   both (the inference group: one decode of each test recording for the UBFC-rPPG and PURE checkpoints).
Checks and output format: tools/infer_index_709.py main (unchanged; imported).
Usage: infer_index_723.py GROUP OUT_DIR   (GROUP: T1U_<b>, T1P_<b> or T1_<b>; b: PhysNet, FPm, RhythmFormer)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 7.23f: published in tools/a11/; infer_index_709.py is in tools/
import infer_index_709 as T  # noqa: E402

C = Path(__file__).resolve().parents[2] / 'cache' / 'train723'
S1, S2 = (20261131, 20261132, 20261133), (20261148, 20261149, 20261150)
g, out = sys.argv[1], sys.argv[2]
kind, b = g.split('_', 1)
assert kind in ('T1U', 'T1P', 'T1') and b in T.BB, g
plan = []
if kind in ('T1U', 'T1'):
    plan += [(b, '(i-R-b1low)', s, C / f'T1_UBFC_{b}_iR_s{s}', 'A11 item 5 (T-1, UBFC-rPPG)') for s in S1 + S2]
    plan += [(b, '(i-M-b1low)', s, C / f'T1_UBFC_{b}_iM_s{s}', 'A11 item 5 (T-1, UBFC-rPPG)') for s in S1 + S2]
    plan += [(b, '(i-pc-b1low)', s, C / f'T1_UBFC_{b}_i-pc_s{s}', 'A11 item 5 (T-1, UBFC-rPPG)') for s in S2]
if kind in ('T1P', 'T1'):
    plan += [(b, '(i-M)', s, C / f'T1_PURE_{b}_iM_s{s}', 'A11 item 5 (T-1, PURE)') for s in (S1 if b == 'RhythmFormer' else S1 + S2)]
T.planned = lambda group: plan
sys.argv = [sys.argv[0], g, out]
T.main()
