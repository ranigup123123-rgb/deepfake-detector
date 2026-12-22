import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from src.classifier import DeepfakeClassifier
from src.faces import FaceCropper
from src.frames import extract_frames

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="path to an image or a video")
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--min-conf", type=float, default=0.7)
    args = ap.parse_args()

    path = Path(args.path)
    if path.suffix.lower() in VIDEO_EXT:
        items, _ = extract_frames(path, args.frames)
    else:
        img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        items = [(0, np.array(img))]

    cropper = FaceCropper(min_confidence=args.min_conf)
    clf = DeepfakeClassifier()
    print(f"Device: {clf.device}")

    indices, crops = [], []
    for idx, rgb in items:
        faces = cropper.detect(rgb)
        if faces:
            indices.append(idx)
            crops.append(faces[0]["crop"])
    cropper.close()

    if not crops:
        print("No faces found, nothing to classify.")
        return

    scores = clf.predict_fake_prob(crops)
    print("\nframe   P(fake)")
    for i, s in zip(indices, scores):
        print(f"{i:>5}   {s:.3f}")

    mean_s, max_s = float(np.mean(scores)), float(np.max(scores))
    verdict = "AI-Manipulated" if mean_s >= 0.5 else "Real"
    print(f"\nFaces classified: {len(scores)}")
    print(f"Mean P(fake): {mean_s:.3f} | Max P(fake): {max_s:.3f}")
    print(f"Verdict (mean >= 0.5): {verdict}")


if __name__ == "__main__":
    main()