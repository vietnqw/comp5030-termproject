"""Alerters: per-frame state -> (warning active, send notification now)."""
from posture.scorers import BAD


class Instant:
    """V0: warn on every bad frame; at most one notification per cooldown."""

    def __init__(self, cooldown=5.0):
        self.cooldown, self.last_notify = cooldown, None

    def update(self, state, t):
        active = state in BAD
        notify = active and (self.last_notify is None or t - self.last_notify >= self.cooldown)
        if notify:
            self.last_notify = t
        return active, notify


class Debounced:
    """V0.1: warn after bad for >= on_secs, clear after not-bad for >= off_secs; notify on each new warning."""

    def __init__(self, on_secs=10.0, off_secs=3.0):
        self.on_secs, self.off_secs = on_secs, off_secs
        self.active, self.since = False, None  # since = start of the current run that would flip `active`

    def update(self, state, t):
        flips = (state in BAD) != self.active
        if not flips:
            self.since = None
            return self.active, False
        if self.since is None:
            self.since = t
        if t - self.since >= (self.off_secs if self.active else self.on_secs):
            self.active, self.since = not self.active, None
            return self.active, self.active
        return self.active, False


ALERTERS = {"instant": Instant, "debounced": Debounced}
