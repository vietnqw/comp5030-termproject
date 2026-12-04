from posture.alerts import Debounced, Instant


def run(alerter, states, dt=1.0):
    return [alerter.update(s, i * dt) for i, s in enumerate(states)]


def test_instant_warns_first_bad_frame_with_cooldown():
    out = run(Instant(cooldown=5), ["good", "slouch"] + ["slouch"] * 6)
    assert out[0] == (False, False) and out[1] == (True, True)
    assert [n for _, n in out].count(True) == 2  # t=1 and t=6


def test_debounced_on_after_n_secs_off_after_hysteresis():
    states = ["slouch"] * 12 + ["good"] * 2 + ["slouch"] + ["good"] * 4
    out = run(Debounced(on_secs=10, off_secs=3), states)
    active = [a for a, _ in out]
    assert active[:10] == [False] * 10 and active[10]  # on at t=10
    assert all(active[10:18])  # 2 s good + 1 bad frame resets the off-timer
    assert not active[18]  # t=15..18 good for 3 s
    assert [n for _, n in out].count(True) == 1


def test_debounced_short_slouch_never_warns():
    out = run(Debounced(on_secs=10), (["slouch"] * 5 + ["good"]) * 4)
    assert not any(a for a, _ in out)


def test_away_clears_warning():
    out = run(Debounced(on_secs=2, off_secs=3), ["slouch"] * 3 + ["away"] * 4)
    assert out[2][0] and not out[-1][0]
