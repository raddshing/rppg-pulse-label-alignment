"""OPS2 7.23 5.3 (c): rPPG-Toolbox settings (commit b7500b8: configs/train_configs/PURE_PURE_UBFC-rPPG_PHYSNET_BASIC.yaml,
configs/infer_configs/PURE_UBFC-rPPG_PHYSNET_BASIC.yaml, main.py, neural_methods/trainer/PhysnetTrainer.py, BaseLoader) beside
ours (PhysNet (0): vendor reports/st9t/st9t_settings.json, which names the toolbox training config by SHA-256; evaluation:
the rule-4 UBFC path and the I-1 main rule). Writes outputs/723/B/i1_pipeline_c.csv (refuses to overwrite)."""
import csv
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / 'outputs' / '723' / 'B' / 'i1_pipeline_c.csv'
ROWS = [
    ('preprocessing', 'frame rate', 'FS 30: every frame at 1/30 s (frame units)',
     'sensitivity 2 and rule 4: the same (span (frames - 1)/30); I-1 main: frame times interpolated to a 30 Hz grid'),
    ('preprocessing', 'face crop', 'Haar cascade on the first frame, large box x1.5, no dynamic detection',
     'the same (HC 1.5 box on frame 0, as the toolbox view)'),
    ('preprocessing', 'input size', '72 x 72 (cv2 resize), 128 frames', 'the same (72 x 72 INTER_AREA, 128 frames)'),
    ('preprocessing', 'input normalization', 'DiffNormalized: (x[t+1] - x[t]) / (x[t+1] + x[t] + 1e-7), divided by its std over the video',
     'the same (src/st9g/preprocess.diff_normalize_data on the recording)'),
    ('preprocessing', 'label normalization', 'DiffNormalized label', 'the same (diff_normalize_label)'),
    ('preprocessing', 'chunk length', '128, non-overlapping, last incomplete chunk dropped', 'the same'),
    ('preprocessing', 'recording-level readout', 'calculate_metric_per_video: concatenated chunks, FFT, band 0.75-2.5 Hz',
     'the same function on the stored waveform (pipeline check)'),
    ('training', 'subjects', 'PURE BEGIN 0.0, END 0.8 of the sorted recordings (47 of 59)',
     'PURE subjects 01-08, the same 47 recordings (frozen split)'),
    ('training', 'steps', '30 epochs; one pass over the 743 chunks per epoch at batch 4 (186 steps)',
     '30 epochs x 186 steps, batch 4 (four originals for arm (0))'),
    ('training', 'learning rate', '9e-3, Adam, OneCycleLR over all steps', 'the same'),
    ('training', 'loss', 'negative Pearson', 'the same (archived negative Pearson)'),
    ('training', 'model selection', 'last epoch (TEST.USE_LAST_EPOCH True; validation unused)', 'the same (final_epoch.pth)'),
    ('training', 'randomness', 'seed of main.py (torch/numpy/random and loader generators); DataLoader shuffle each epoch',
     'seeds 20261131-33; sample order default_rng([seed, 0]) permutations continuing across epochs'),
    ('weights', 'checkpoint', 'final_model_release/PURE_PhysNet_DiffNormalized.pth (published; SHA-256 cf295ff0...)',
     'st9t_PhysNet_0_<seed>/final_epoch.pth (three seeds)'),
]


def main():
    if OUT.exists():
        sys.exit('exists')
    with open(OUT, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['part', 'setting', 'rPPG-Toolbox (b7500b8)', 'ours'])
        w.writerows(ROWS)
    print(len(ROWS), 'rows')


if __name__ == '__main__':
    main()
