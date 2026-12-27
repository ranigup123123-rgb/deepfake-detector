import argparse
import gc
from pathlib import Path

import numpy as np
import pandas as pd

from src.classifier import DeepfakeClassifier
from src.faces import FaceCropper
from src.pipeline import load_rgb_image

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp"}

# Short name -> HuggingFace model id. Edit this dict to add or remove models.
MODELS = {
    "prithiv-v2": "prithivMLmods/Deep-Fake-Detector-v2-Model",
    "prithiv-exp-02-21": "prithivMLmods/Deepfake-Detection-Exp-02-21",
    "dima806-deepfake": "dima806/deepfake_vs_real_image_detection",
    "dima806-ai-faces": "dima806/human_faces_ai_vs_real_image_detection",
    "organika-sdxl": "Organika/sdxl-detector",
    "smogy-ai": "Smogy/SMOGY-Ai-images-detector",
}


def collect_images(paths):
    files = []
    for p in map(Path, paths):
        if p.is_dir():
            files += sorted(f for f in p.rglob("*") if f.suffix.lower() in IMG_EXT)
        elif p.suffix.lower() in IMG_EXT:
            files.append(p)
    return files


def main():
    ap = argparse.ArgumentParser(description="Compare several detectors on face crops")
    ap.add_argument("paths", nargs="+", help="image files and/or folders")
    ap.add_argument("--face-conf", type=float, default=0.7)
    ap.add_argument("--models", nargs="*", default=list(MODELS), help="subset of model names")
    args = ap.parse_args()

    files = collect_images(args.paths)
    if not files:
        raise SystemExit("No images found.")

    # Detect faces once, reuse the crops for every model
    cropper = FaceCropper(min_confidence=args.face_conf)
    names, crops = [], []
    for f in files:
        img = load_rgb_image(f)
        faces = cropper.detect(np.array(img))
        if faces:
            names.append(f.name)
            crops.append(faces[0]["crop"])
        else:
            print(f"[skip] no face in {f.name}")
    cropper.close()
    if not crops:
        raise SystemExit("No faces found in any image.")

    table = {"image": names}
    for short in args.models:
        model_id = MODELS.get(short, short)
        try:
            clf = DeepfakeClassifier(model_id)
        except Exception as exc:  # unknown labels, download problem, etc.
            print(f"[skip] {short}: {exc}")
            continue
        print(f"[ok]   {short}: fake index = {clf.fake_idx}, labels = {clf.model.config.id2label}")
        table[short] = [round(p, 3) for p in clf.predict_fake_prob(crops)]
        clf.close()
        del clf
        gc.collect()

    df = pd.DataFrame(table)
    pd.set_option("display.width", 200)
    print("\nP(fake) per model (closer to 1.0 = model thinks it is fake)\n")
    print(df.to_string(index=False))

    Path("outputs").mkdir(exist_ok=True)
    df.to_csv("outputs/model_comparison.csv", index=False)
    print("\nSaved: outputs/model_comparison.csv")


if __name__ == "__main__":
    main()