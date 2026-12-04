"""Alerters: per-frame state -> (warning active, send notification now)."""
import collections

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
    """V0.1: warn when >= frac of the last on_secs was bad; clear when <= 1-frac of the last off_secs was bad.

    Fractions, not unbroken runs, so frames flickering around a threshold (or brief `away`) don't reset the timer.
    """

    def __init__(self, on_secs=10.0, off_secs=3.0, frac=0.7):
        self.on_secs, self.off_secs, self.frac = on_secs, off_secs, frac
        self.active, self.history = False, collections.deque()  # (t, is_bad)

    def _bad_frac(self, t, secs):
        if t - self.history[0][0] < secs:
            return None  # window not filled yet
        window = [bad for s, bad in self.history if t - s <= secs]
        return sum(window) / len(window)

    def update(self, state, t):
        self.history.append((t, state in BAD))
        # keep one frame at/before the window start so "filled" can be detected at any frame rate
        while len(self.history) > 1 and t - self.history[1][0] >= max(self.on_secs, self.off_secs):
            self.history.popleft()
        frac = self._bad_frac(t, self.off_secs if self.active else self.on_secs)
        if frac is None or (frac < self.frac if not self.active else frac > 1 - self.frac):
            return self.active, False
        self.active = not self.active
        self.history.clear()  # each new state needs a fresh window, so old bad frames can't re-trigger
        return self.active, self.active


ALERTERS = {"instant": Instant, "debounced": Debounced}
