"""Scorers: calibrate on upright features, then map features -> (state, reasons)."""
import statistics

from posture.features import FEATURES

BAD = {"slouch", "forward_head"}


class RuleV0:
    """Baseline: fixed thresholds vs. calibrated reference, raw face width."""
    lean_feature = "face_width"

    def __init__(self, drop=0.15, lean=0.15, pitch=15.0):
        self.drop, self.lean, self.pitch = drop, lean, pitch
        self.ref = None

    def calibrate(self, rows):
        self.ref = {k: statistics.median(r[k] for r in rows) for k in FEATURES}

    def score(self, f):
        if f is None:
            return "away", []
        ref, reasons = self.ref, []
        if f["head_drop"] < ref["head_drop"] * (1 - self.drop):
            reasons.append("head_drop")
        if f[self.lean_feature] > ref[self.lean_feature] * (1 + self.lean):
            reasons.append(self.lean_feature)
        if f["head_pitch"] - ref["head_pitch"] > self.pitch:
            reasons.append("head_pitch")
        state = "slouch" if "head_drop" in reasons else "forward_head" if reasons else "good"
        return state, reasons


class RuleV01(RuleV0):
    """V0.1: distance-invariant lean feature + EMA-smoothed features."""
    lean_feature = "face_over_shoulder"

    def __init__(self, alpha=0.3, drop=0.2, lean=0.25, pitch=7.0):  # tuned on recorded clips (see README)
        super().__init__(drop, lean, pitch)
        self.alpha, self.ema = alpha, None

    def calibrate(self, rows):
        super().calibrate(rows)
        self.ema = None

    def score(self, f):
        if f is None:
            self.ema = None
            return "away", []
        a = self.alpha
        self.ema = dict(f) if self.ema is None else {k: a * f[k] + (1 - a) * self.ema[k] for k in f}
        return super().score(self.ema)


SCORERS = {"rule_v0": RuleV0, "rule_v01": RuleV01}
