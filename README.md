# Posture app

Real-time warning when you sit with bad posture, using only the laptop front webcam (CPU, MediaPipe).

## Install and run
Needs [uv](https://docs.astral.sh/uv/). Python 3.12 is pinned (MediaPipe wheels).

```sh
uv sync
uv run python -m posture.app --version v0 --log logs/s1.csv
uv run python -m posture.app --version v0.1
uv run pytest
```
Models are downloaded to `models/` on first run.

Sit upright for the first 5 s (`--calib-secs`): the median of each feature becomes your reference.

| Key | Action |
|---|---|
| `c` | recalibrate |
| `q` | quit and print the session summary (% time per state) |

Options: `--version` (default: latest), `--source` webcam index or video file, `--log` per-frame CSV, `--record out.mp4` saves raw frames
(frame rate measured over the first 2 s).

## Pipeline
`landmarks.py` (Pose + Face Landmarker) → `features.py` → `scorers.py` → `alerts.py` →
`app.py` (overlay, OS notification, CSV log). States: `good | slouch | forward_head | away` (+ `calibrating`).

Features: `head_drop = (shoulder_mid_y - nose_y) / shoulder_width`, `face_width` (/ frame width),
`face_over_shoulder = face_width / shoulder_width`, `head_pitch` (degrees, down > 0).

## Versions
Defined in `posture/versions.py`: each version is a scorer (`scorers.py`) + alerter (`alerts.py`) with its
settings. To add one, write the new scorer or alerter class if needed and add one entry to `VERSIONS`; the app's
`--version` and the evaluation table pick it up.

### `v0` baseline: `RuleV0` + `Instant`
Same rules as existing front-webcam apps. Bad if, vs. reference: `head_drop` falls > 15% (`slouch`),
`face_width` grows > 15% or `head_pitch` goes down > 15° (`forward_head`). Warns on the first bad frame,
one notification per 5 s.

### `v0.1`: `RuleV01` + `Debounced`
- `face_over_shoulder` replaces raw `face_width`, so moving the chair closer while upright is not a lean.
- Features smoothed with an EMA (α = 0.3).
- Thresholds `head_drop` > 20%, `face_over_shoulder` > 25%, `head_pitch` > 7°, chosen on one person's clips
  (V0 keeps 15% / 15% / 15°).
- Warning when ≥ 70% of the last 10 s was bad, cleared when ≤ 30% of the last 3 s was bad; one notification per
  warning. Fractions, so frames flickering around a threshold don't reset the timer.

## Evaluation
Record labelled clips with `--record clips/<person>_<label>.mp4`, label one of `upright` (5 min), `slouch`,
`forward_head`, `phone`, `closer_upright`. Then:

```sh
uv run python tools/eval_clips.py clips/
```
Each person is calibrated on the first 5 s of their `upright` clip. The script prints, per version:
per-state F1 over frames, notifications per hour on `upright` + `closer_upright`, mean seconds to the first warning on
bad clips, and bad clips never warned. `phone` counts as `forward_head`.

`clips/` and `logs/` are git-ignored: record classmates only with consent and keep the videos local.
