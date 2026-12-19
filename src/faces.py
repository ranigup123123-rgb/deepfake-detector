import urllib.request
from pathlib import Path

import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from PIL import Image

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
)
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "blaze_face_short_range.tflite"


def ensure_model(path=MODEL_PATH):
    """ Downloads the face detector model if it is not found locally."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.stat().st_size == 0:
        print(f"Downloading face detector model -> {path}")
        urllib.request.urlretrieve(MODEL_URL, str(path))
    return path


class FaceCropper:
    def __init__(self, min_confidence=0.5, margin=0.25):
        model_bytes = ensure_model().read_bytes()
        options = vision.FaceDetectorOptions(
            base_options=mp_python.BaseOptions(model_asset_buffer=model_bytes),
            running_mode=vision.RunningMode.IMAGE,
            min_detection_confidence=min_confidence,
        )
        self.detector = vision.FaceDetector.create_from_options(options)
        self.margin = margin

    def detect(self, rgb):
        """ Extracts all faces from an RGB uint8 image, sorted by size (largest face first).
        Returns list of dicts: {"box": (x1, y1, x2, y2), "score": float, "crop": PIL.Image}
        """
        rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.detector.detect(mp_image)

        h, w = rgb.shape[:2]
        faces = []
        for det in result.detections:
            bb = det.bounding_box
            mx = int(bb.width * self.margin)
            my = int(bb.height * self.margin)
            x1 = max(0, bb.origin_x - mx)
            y1 = max(0, bb.origin_y - my)
            x2 = min(w, bb.origin_x + bb.width + mx)
            y2 = min(h, bb.origin_y + bb.height + my)
            if x2 <= x1 or y2 <= y1:
                continue
            faces.append({
                "box": (x1, y1, x2, y2),
                "score": float(det.categories[0].score),
                "crop": Image.fromarray(rgb[y1:y2, x1:x2]),
            })

        faces.sort(
            key=lambda f: (f["box"][2] - f["box"][0]) * (f["box"][3] - f["box"][1]),
            reverse=True,
        )
        return faces

    def close(self):
        self.detector.close()