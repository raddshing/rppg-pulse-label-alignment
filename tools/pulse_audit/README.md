# pulse_audit

Polarity and delay audit of an rPPG training corpus: how the facial pulse signal relates to the contact signal. One run gives
one row of Suppl. Table S2 for the corpus (sign and lag of the largest-magnitude correlation, slope of the signed-correlation
lag on the half period, harmonic phase decision, contact waveform rise/fall ratio and derivative skewness), and the
per-recording values behind it.

## Requirements

Python 3.8+, NumPy, SciPy, OpenCV (`cv2`), MediaPipe (Face Landmarker task API) and the MediaPipe model file
`face_landmarker.task`. `face_mask_indices.json` (landmark index groups of the face mesh) must stay next to `pulse_audit.py`.

## Input

A CSV list of recordings with the columns `recording_id`, `subject_id`, `video`, `ppg` and optionally `fps`:

- `video`: a video file (read in frame order with OpenCV) or a folder of image frames (sorted by file name);
- `ppg`: the contact signal with one value per video frame (`.npy`, or a text/CSV file of numbers in frame order);
- `fps`: frame rate of the recording (default 30). It is used for the harmonic phase; the band-pass filters assume 30 Hz,
  as in the paper.

## Run

```
python pulse_audit.py LIST.csv OUT_DIR --model face_landmarker.task --workers 4
```

`OUT_DIR` gets `contexts.csv` (per 300-frame context), `recordings.csv` (per recording) and `summary.csv` (the corpus row).

## Checklist

1. Put one contact value per video frame. If the contact signal has its own clock, resample it onto the frame times first
   (a constant time offset between the two clocks appears as a lag and is part of what is audited).
2. Check that every recording has at least one complete 300-frame context and that `contexts_ok` (contexts with a face in
   the frames) is close to `contexts` in `recordings.csv`.
3. Read the sign of the largest |correlation| (`sign`, `lag_abs`, `corr_abs`) per recording and the corpus majority sign in
   `summary.csv`. Recordings with small |correlation| (for example below 0.3) carry little information on sign and lag.
4. Compare the signed-correlation lag (`lag_signed15`) with the half period (`half_period_frames`): a negative majority sign
   together with a slope near -1 of the signed lag on T0/2 means that a delay fitted by signed correlation absorbs the
   negative polarity as a half-period delay.
5. Check the harmonic phase decision: a negative decision agrees with a negative sign; `undecided` means low coherence or a
   phase between the two decision regions.
6. Check the contact waveform: a blood-volume form rises faster than it falls (rise/fall ratio < 1, positive derivative
   skewness). A light-intensity form (inverted) gives the opposite.
7. For editing and lag-preserving resampling, use the corpus sign and the median lag of the majority-sign recordings
   (s, d) from steps 3-4 rather than a lag fitted by signed correlation.
