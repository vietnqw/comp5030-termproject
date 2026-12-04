"""App versions: each is a (scorer, alerter) pair with its settings. Add a version = add one entry."""
from posture.alerts import Debounced, Instant
from posture.scorers import RuleV0, RuleV01

VERSIONS = {
    # Baseline, same rules as existing front-webcam apps: raw face width, warn on any bad frame.
    "v0": lambda: (RuleV0(drop=0.15, lean=0.15, pitch=15.0), Instant(cooldown=5.0)),
    # Face/shoulder ratio + EMA, thresholds tuned on recorded clips, warn on >=70% bad over 10 s.
    "v0.1": lambda: (RuleV01(alpha=0.3, drop=0.2, lean=0.25, pitch=7.0), Debounced(on_secs=10.0, off_secs=3.0, frac=0.7)),
}
