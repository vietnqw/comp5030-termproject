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
Each frame goes through five steps, one file each in `posture/`:

1. `landmarks.py`: MediaPipe Pose + Face find the nose, shoulders, face edges and head tilt (no person → `away`).
2. `features.py`: turns them into numbers:
   - `head_drop`: (shoulder line − nose height) ÷ shoulder width; falls when you slouch.
   - `face_width`: ÷ frame width; grows when you lean in **or** move closer.
   - `face_over_shoulder`: face width ÷ shoulder width; grows when you lean in, not when you move closer.
   - `head_pitch`: degrees, grows when you look down.
3. `scorers.py`: compares them with your 5 s calibration → `good`, `slouch` (head dropped) or `forward_head`
   (leaned in or looking down).
4. `alerts.py`: decides whether to warn.
5. `app.py`: window, red banner, desktop notification, CSV log.

## Versions
A version is a step 3 + step 4 choice with its settings: one entry in `posture/versions.py`. To try something new,
add an entry there (and a class in `scorers.py` or `alerts.py` if needed); `--version` and the evaluation pick it up.

| | `v0` baseline (what existing apps do) | `v0.1` |
|---|---|---|
| Lean measured by | `face_width` | `face_over_shoulder` |
| Bad when (head drop / lean / pitch) | −15% / +15% / +15° | −20% / +25% / +7° |
| Smoothing | none | average over recent frames (EMA, α = 0.3) |
| Warns | on any bad frame (≤ 1 notification per 5 s) | when ≥ 70% of the last 10 s was bad; clears when ≤ 30% of the last 3 s was |

## Evaluation
Record labelled clips with `--record clips/<person>_<label>.mp4`, label one of `upright` (5 min), `slouch`,
`forward_head`, `phone`, `closer_upright`. Then:

```sh
uv run python tools/eval_clips.py clips/
```
Each person is calibrated on the first 5 s of their `upright` clip. Per version:
- **false alarms/h**: notifications per hour on `upright` + `closer_upright` (should be 0).
- **warns on X after**: seconds from the start of a bad clip to the first warning (mean over people; `never` = missed).
- **F1**: per-frame state accuracy, before the warning logic. `phone` counts as `forward_head`.

Results (one person, 6 min of clips; `v0.1` thresholds were tuned on these same clips, so its numbers are optimistic):

| version | false alarms/h | warns on slouch after | warns on forward_head after | warns on phone after | F1 good | F1 slouch | F1 forward_head |
|---|---|---|---|---|---|---|---|
| v0 | 195 | 2 s | never | 9 s | 0.80 | 0.74 | 0.00 |
| v0.1 | 0 | 10 s | never | 18 s | 0.91 | 0.86 | 0.38 |

`clips/` and `logs/` are git-ignored: record classmates only with consent and keep the videos local.
