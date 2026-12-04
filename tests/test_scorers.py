import pytest

from posture.scorers import RuleV0, RuleV01

REF = {"head_drop": 1.0, "face_width": 0.16, "shoulder_width": 0.31, "face_over_shoulder": 0.5, "head_pitch": 0.0}


def calibrated(cls):
    s = cls()
    s.calibrate([REF, {k: v * 1.01 for k, v in REF.items()}, {k: v * 0.99 for k, v in REF.items()}])
    return s


@pytest.mark.parametrize("cls", [RuleV0, RuleV01])
@pytest.mark.parametrize("change, state", [
    ({}, "good"),
    ({"head_drop": 0.8}, "slouch"),
    ({"head_pitch": 20.0}, "forward_head"),
    (None, "away"),
])
def test_states(cls, change, state):
    s = calibrated(cls)
    f = None if change is None else REF | change
    for _ in range(20):  # let V0.1's EMA settle
        got, _ = s.score(f)
    assert got == state


def test_closer_upright_v0_warns_v01_does_not():
    closer = REF | {"face_width": 0.16 * 1.3, "shoulder_width": 0.31 * 1.3}
    assert calibrated(RuleV0).score(closer)[0] == "forward_head"
    s = calibrated(RuleV01)
    assert all(s.score(closer)[0] == "good" for _ in range(20))


def test_lean_flags_both():
    lean = REF | {"face_width": 0.16 * 1.3, "face_over_shoulder": 0.5 * 1.3}
    assert calibrated(RuleV0).score(lean)[0] == "forward_head"
    s = calibrated(RuleV01)
    assert [s.score(lean)[0] for _ in range(20)][-1] == "forward_head"


def test_ema_ignores_single_spike():
    s = calibrated(RuleV01)
    s.score(REF)
    assert s.score(REF | {"head_drop": 0.8})[0] == "good"  # 0.3*0.8 + 0.7*1.0 = 0.94 > 0.85
