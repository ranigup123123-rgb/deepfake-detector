import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from src.faces import FaceCropper
from src.frames import extract_frames

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="image ya video ka path")
    ap.add_argument("--frames", type=int, default=16)
    args = ap.parse_args()

    path = Path(args.path)
    out = Path("outputs") / "step2"
    out.mkdir(parents=True, exist_ok=True)

    if path.suffix.lower() in VIDEO_EXT:
        items, info = extract_frames(path, args.frames)
        print(f"Video: {info['total_frames']} frames, {info['fps']:.1f} fps, sampled {len(items)}")
    else:
        img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        items = [(0, np.array(img))]

    cropper = FaceCropper()
    found = 0
    for idx, rgb in items:
        faces = cropper.detect(rgb)
        if not faces:
            print(f"frame {idx}: no face")
            continue
        best = faces[0]
        found += 1
        best["crop"].save(out / f"crop_{idx:06d}.jpg")

        x1, y1, x2, y2 = best["box"]
        annotated = rgb.copy()
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 3)
        Image.fromarray(annotated).save(out / f"frame_{idx:06d}.jpg")
        print(f"frame {idx}: {len(faces)} face(s), best score {best['score']:.2f}")

    cropper.close()
    print(f"\nFaces mile {found}/{len(items)} frames mein. Output: {out}")


if __name__ == "__main__":
    main()