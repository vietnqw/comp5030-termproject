"""Landmark dict -> posture features."""
import math

FEATURES = ["head_drop", "face_width", "shoulder_width", "face_over_shoulder", "head_pitch"]


def extract(lm):
    sw = math.dist(lm["l_sh"], lm["r_sh"])
    fw = math.dist(lm["face_l"], lm["face_r"])
    shoulder_mid_y = (lm["l_sh"][1] + lm["r_sh"][1]) / 2
    return {
        "head_drop": (shoulder_mid_y - lm["nose"][1]) / sw,
        "face_width": fw / lm["frame_w"],
        "shoulder_width": sw / lm["frame_w"],
        "face_over_shoulder": fw / sw,
        "head_pitch": lm["pitch"],
    }
