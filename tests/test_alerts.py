from posture.alerts import Debounced, Instant


def run(alerter, states, dt=1.0):
    return [alerter.update(s, i * dt) for i, s in enumerate(states)]


def test_instant_warns_first_bad_frame_with_cooldown():
    out = run(Instant(cooldown=5), ["good", "slouch"] + ["slouch"] * 6)
    assert out[0] == (False, False) and out[1] == (True, True)
    assert [n for _, n in out].count(True) == 2  # t=1 and t=6


def test_debounced_on_after_n_secs_off_after_hysteresis():
    states = ["slouch"] * 11 + ["slouch", "good", "good", "slouch"] + ["good"] * 4
    out = run(Debounced(on_secs=10, off_secs=3), states)
    active = [a for a, _ in out]
    assert active[:10] == [False] * 10 and active[10]  # on at t=10
    assert all(active[10:15])  # t=11..14 is 50% bad: stays on
    assert not active[15]  # t=12..15 is 25% bad: off
    assert [n for _, n in out].count(True) == 1


def test_debounced_warns_through_flicker():
    # 4 bad, 1 good, repeating: 80% bad, never 10 s unbroken
    out = run(Debounced(on_secs=10), (["forward_head"] * 4 + ["good"]) * 6, dt=0.5)
    assert any(a for a, _ in out)


def test_debounced_short_slouch_never_warns():
    out = run(Debounced(on_secs=10), (["slouch"] * 2 + ["good"] * 4) * 4)
    assert not any(a for a, _ in out)


def test_debounced_no_retrigger_right_after_clear():
    states = ["slouch"] * 11 + ["good"] * 4 + ["slouch"] * 3
    active = [a for a, _ in run(Debounced(on_secs=10, off_secs=3), states)]
    assert active[10] and not active[14] and not any(active[14:])


def test_away_clears_warning():
    out = run(Debounced(on_secs=2, off_secs=3), ["slouch"] * 3 + ["away"] * 4)
    assert out[2][0] and not out[-1][0]
