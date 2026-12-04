"""MediaPipe Pose + Face landmarks -> named pixel points and head pitch."""
import math
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

MODELS = Path(__file__).resolve().parent.parent / "models"
URLS = {
    "pose": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    "face": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
}
POSE_POINTS = {"nose": 0, "l_ear": 7, "r_ear": 8, "l_sh": 11, "r_sh": 12}
FACE_EDGES = {"face_l": 234, "face_r": 454}  # cheek contour points
MIN_VISIBILITY = 0.5


def _model(name):
    path = MODELS / Path(URLS[name]).name
    if not path.exists():
        MODELS.mkdir(exist_ok=True)
        print(f"downloading {path.name} ...")
        urllib.request.urlretrieve(URLS[name], path)
    return str(path)


class Landmarker:
    def __init__(self):
        mode = vision.RunningMode.VIDEO
        self.pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=_model("pose")), running_mode=mode))
        self.face = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=_model("face")), running_mode=mode,
            output_facial_transformation_matrixes=True))
        self.last_ms = -1

    def detect(self, frame_bgr, t):
        """Return {name: (x, y) pixels, 'pitch': degrees (down > 0), 'frame_w': px} or None if no person."""
        ms = max(int(t * 1000), self.last_ms + 1)  # VIDEO mode needs strictly increasing timestamps
        self.last_ms = ms
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        pose = self.pose.detect_for_video(image, ms)
        face = self.face.detect_for_video(image, ms)
        if not pose.pose_landmarks or not face.face_landmarks:
            return None
        h, w = frame_bgr.shape[:2]
        p, f = pose.pose_landmarks[0], face.face_landmarks[0]
        if min(p[i].visibility for i in (0, 11, 12)) < MIN_VISIBILITY:
            return None
        out = {k: (p[i].x * w, p[i].y * h) for k, i in POSE_POINTS.items()}
        out |= {k: (f[i].x * w, f[i].y * h) for k, i in FACE_EDGES.items()}
        # Face forward axis in camera space (y up); pointing down -> positive pitch.
        rot = face.facial_transformation_matrixes[0][:3, :3]
        out["pitch"] = math.degrees(math.asin(max(-1.0, min(1.0, -rot[1, 2]))))
        out["frame_w"] = w
        return out
