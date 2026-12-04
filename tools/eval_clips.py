"""Run every (scorer, alerter) pair on labelled clips/<person>_<label>.mp4 and print a comparison table."""
import argparse
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from posture.alerts import ALERTERS  # noqa: E402
from posture.app import frames  # noqa: E402
from posture.features import extract  # noqa: E402
from posture.landmarks import Landmarker  # noqa: E402
from posture.scorers import SCORERS  # noqa: E402

TRUTH = {"upright": "good", "closer_upright": "good", "slouch": "slouch",
         "forward_head": "forward_head", "phone": "forward_head"}
GOOD_CLIPS = {"upright", "closer_upright"}


def parse(stem):
    for label in sorted(TRUTH, key=len, reverse=True):  # longest first: closer_upright before upright
        if stem.endswith("_" + label):
            return stem[: -len(label) - 1], label
    return None


def clip_features(path):
    lmk = Landmarker()  # fresh per clip: VIDEO mode timestamps restart at 0
    return [(t, extract(lm) if (lm := lmk.detect(frame, t)) else None) for t, frame in frames(path)]


def f1(pairs, cls):
    tp = sum(p == cls and y == cls for y, p in pairs)
    fp = sum(p == cls and y != cls for y, p in pairs)
    fn = sum(p != cls and y == cls for y, p in pairs)
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def evaluate(clips, scorer_cls, alerter_cls, calib_secs):
    pairs, alarms, good_secs, delays = [], 0, 0.0, []
    for (person, label), rows in clips.items():
        scorer, alerter = scorer_cls(), alerter_cls()
        upright = clips.get((person, "upright"))
        calib = [f for t, f in upright if t < calib_secs and f] if upright else []
        if not calib:
            print(f"skip {person}_{label}: no usable {person}_upright calibration", file=sys.stderr)
            continue
        scorer.calibrate(calib)
        start = calib_secs if label == "upright" else 0.0  # don't score the calibration window itself
        first_warn = None
        for t, f in rows:
            if t < start:
                continue
            state, _ = scorer.score(f)
            active, notify = alerter.update(state, t)
            pairs.append((TRUTH[label], state))
            if label in GOOD_CLIPS:
                alarms += notify
            elif active and first_warn is None:
                first_warn = t - start
        if label in GOOD_CLIPS and rows:
            good_secs += rows[-1][0] - start
        elif label not in GOOD_CLIPS:
            delays.append(first_warn)
    warned = [d for d in delays if d is not None]
    return {
        **{f"F1 {c}": f1(pairs, c) for c in ("good", "slouch", "forward_head")},
        "false alarms/h": alarms / (good_secs / 3600) if good_secs else float("nan"),
        "warn delay s": sum(warned) / len(warned) if warned else float("nan"),
        "missed bad clips": f"{len(delays) - len(warned)}/{len(delays)}",
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("clips_dir", type=Path)
    ap.add_argument("--calib-secs", type=float, default=5.0)
    args = ap.parse_args()

    clips = {}
    for path in sorted(args.clips_dir.glob("*.mp4")):
        key = parse(path.stem)
        if key is None:
            print(f"skip {path.name}: label not in {sorted(TRUTH)}", file=sys.stderr)
            continue
        print(f"landmarks: {path.name}", file=sys.stderr)
        clips[key] = clip_features(path)
    if not clips:
        raise SystemExit(f"no labelled clips in {args.clips_dir}")

    rows = {f"{s}+{a}": evaluate(clips, SCORERS[s], ALERTERS[a], args.calib_secs)
            for s, a in itertools.product(SCORERS, ALERTERS)}
    cols = list(next(iter(rows.values())))
    print("| pair | " + " | ".join(cols) + " |")
    print("|---" * (len(cols) + 1) + "|")
    for name, r in rows.items():
        print(f"| {name} | " + " | ".join(f"{v:.2f}" if isinstance(v, float) else str(v) for v in r.values()) + " |")


if __name__ == "__main__":
    main()
