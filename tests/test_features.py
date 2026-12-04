import pytest

from posture.features import extract


def lm(scale=1.0, nose_y=100.0, pitch=0.0):
    """Synthetic upright person: shoulders 200 px apart at y=300, face 100 px wide; `scale` = moved closer."""
    return {"nose": (320, 300 - (300 - nose_y) * scale), "l_sh": (320 + 100 * scale, 300), "r_sh": (320 - 100 * scale, 300),
            "face_l": (320 - 50 * scale, 120), "face_r": (320 + 50 * scale, 120), "pitch": pitch, "frame_w": 640}


def test_values():
    f = extract(lm(pitch=7.0))
    assert f["head_drop"] == pytest.approx(1.0)
    assert f["face_width"] == pytest.approx(100 / 640)
    assert f["shoulder_width"] == pytest.approx(200 / 640)
    assert f["face_over_shoulder"] == pytest.approx(0.5)
    assert f["head_pitch"] == 7.0


def test_moving_closer_keeps_ratios():
    near, far = extract(lm(scale=1.3)), extract(lm())
    assert near["face_width"] == pytest.approx(far["face_width"] * 1.3)
    assert near["face_over_shoulder"] == pytest.approx(far["face_over_shoulder"])
    assert near["head_drop"] == pytest.approx(far["head_drop"])
