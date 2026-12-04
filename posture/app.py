"""Live posture warning: capture -> landmarks -> features -> scorer -> alerter -> overlay/notify/log."""
import argparse
import collections
import csv
import time
from pathlib import Path

import cv2

from posture.alerts import ALERTERS
from posture.features import FEATURES, extract
from posture.landmarks import Landmarker
from posture.scorers import BAD, SCORERS

COLORS = {"good": (0, 200, 0), "slouch": (0, 0, 255), "forward_head": (0, 140, 255),
          "away": (160, 160, 160), "calibrating": (255, 200, 0)}


def frames(source):
    """Yield (t seconds, BGR frame) from a webcam index or a video file."""
    live = str(source).isdigit()
    cap = cv2.VideoCapture(int(source) if live else str(source))
    if not cap.isOpened():
        raise SystemExit(f"cannot open source {source}")
    t0 = time.monotonic()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if live:
                frame = cv2.flip(frame, 1)  # mirror view; features are left/right symmetric
            yield (time.monotonic() - t0 if live else cap.get(cv2.CAP_PROP_POS_MSEC) / 1000), frame
    finally:
        cap.release()


def notify(message):
    try:
        from plyer import notification
        notification.notify(title="Posture", message=message, timeout=5)
    except Exception as e:  # notifications are best-effort; the on-screen banner still shows
        print(f"notification failed: {e}")


def draw(frame, lm, state, reasons, active, features):
    if lm:
        pts = {k: tuple(map(int, v)) for k, v in lm.items() if isinstance(v, tuple)}
        cv2.line(frame, pts["l_sh"], pts["r_sh"], (255, 255, 255), 2)
        for p in pts.values():
            cv2.circle(frame, p, 4, (255, 255, 255), -1)
    cv2.putText(frame, state.upper(), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, COLORS[state], 2)
    for i, (k, v) in enumerate((features or {}).items()):
        cv2.putText(frame, f"{k}: {v:.2f}", (10, 60 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    if active:
        h, w = frame.shape[:2]
        cv2.rectangle(frame, (0, h - 40), (w, h), (0, 0, 255), -1)
        cv2.putText(frame, f"Fix your posture: {', '.join(reasons) or state}", (10, h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", default="0", help="webcam index or video file")
    ap.add_argument("--scorer", choices=SCORERS, default="rule_v0")
    ap.add_argument("--alerter", choices=ALERTERS, default="instant")
    ap.add_argument("--log", type=Path, help="per-frame CSV log")
    ap.add_argument("--record", type=Path, help="save raw frames to this .mp4 (for evaluation clips)")
    ap.add_argument("--calib-secs", type=float, default=5.0)
    args = ap.parse_args()

    landmarker = Landmarker()
    scorer, alerter = SCORERS[args.scorer](), ALERTERS[args.alerter]()
    log = writer = None
    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        log = csv.writer(open(args.log, "w", newline=""))
        log.writerow(["t", *FEATURES, "state", "reasons", "active"])
    rec_buffer, counts = [], collections.Counter()
    calib, calib_start, state = [], None, "calibrating"

    for t, frame in frames(args.source):
        if args.record:
            # Measure real fps over the first 2 s before opening the writer, so clip time matches wall time.
            if writer is None:
                rec_buffer.append(frame.copy())
                if t >= 2.0:
                    args.record.parent.mkdir(parents=True, exist_ok=True)
                    h, w = frame.shape[:2]
                    writer = cv2.VideoWriter(str(args.record), cv2.VideoWriter_fourcc(*"mp4v"), (len(rec_buffer) - 1) / t, (w, h))
                    for f in rec_buffer:
                        writer.write(f)
                    rec_buffer = None
            else:
                writer.write(frame)

        lm = landmarker.detect(frame, t)
        features = extract(lm) if lm else None
        if calib_start is None:
            calib_start = t
        if scorer.ref is None:
            state, reasons = "calibrating", []
            if features:
                calib.append(features)
            if t - calib_start >= args.calib_secs and len(calib) >= 10:
                scorer.calibrate(calib)
        else:
            state, reasons = scorer.score(features)
        active, send = alerter.update(state, t)
        if send:
            notify(f"Bad posture: {state.replace('_', ' ')}")
        counts[state] += 1
        if log:
            log.writerow([f"{t:.3f}", *(f"{features[k]:.4f}" if features else "" for k in FEATURES),
                          state, "|".join(reasons), int(active)])

        draw(frame, lm, state, reasons, active, features)
        cv2.imshow("posture", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("c"):
            scorer.ref, calib, calib_start = None, [], t

    if writer:
        writer.release()
    cv2.destroyAllWindows()
    scored = sum(counts[s] for s in ("good", *BAD))
    if scored:
        print(f"good posture {100 * counts['good'] / scored:.0f}% of scored frames "
              + ", ".join(f"{s} {100 * counts[s] / scored:.0f}%" for s in sorted(BAD))
              + f"; away {counts['away']} frames")


if __name__ == "__main__":
    main()
