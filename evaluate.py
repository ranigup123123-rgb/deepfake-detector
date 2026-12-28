import argparse
import gc
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no GUI needed, we only save a PNG
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from compare_models import MODELS, collect_images
from src.classifier import DeepfakeClassifier
from src.faces import FaceCropper
from src.pipeline import load_rgb_image


def load_items(root, limit, seed):
    """Return a list of (path, label) with label 0 = real, 1 = fake."""
    rng = random.Random(seed)
    items = []
    for label, name in ((0, "real"), (1, "fake")):
        files = collect_images([Path(root) / name])
        if not files:
            raise SystemExit(f"No images found in {Path(root) / name}")
        rng.shuffle(files)
        items += [(f, label) for f in files[:limit]]
    return items


def main():
    ap = argparse.ArgumentParser(description="Evaluate detectors on a real/ and fake/ folder")
    ap.add_argument("--root", default="data/eval", help="folder that contains real/ and fake/")
    ap.add_argument("--limit", type=int, default=200, help="max images per class")
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--face-conf", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--margin", type=float, default=0.25,
                    help="extra context added around the face box, as a fraction of its size")
    ap.add_argument("--no-crop", action="store_true",
                    help="skip face detection and feed the whole image to the models")
    ap.add_argument("--tag", default="", help="suffix for output files, e.g. modern or classic")
    args = ap.parse_args()
    suffix = f"_{args.tag}" if args.tag else ""

    items = load_items(args.root, args.limit, args.seed)

    # Crop faces once and reuse them for every model.
    # If no face is found we fall back to the whole image (datasets such as
    # FFHQ are already tightly cropped) and report how often that happened.
    cropper = FaceCropper(min_confidence=args.face_conf, margin=args.margin)
    names, labels, crops, fallback = [], [], [], 0
    for path, label in items:
        try:
            img = load_rgb_image(path)
        except Exception as exc:
            print(f"[skip] unreadable {path.name}: {exc}")
            continue
        faces = [] if args.no_crop else cropper.detect(np.array(img))
        if faces:
            crops.append(faces[0]["crop"])
        else:
            crops.append(img)
            if not args.no_crop:
                fallback += 1
        names.append(str(path))
        labels.append(label)
    cropper.close()

    y = np.array(labels)
    print(f"\nImages: {len(y)} (real={int((y == 0).sum())}, fake={int((y == 1).sum())}), "
          f"{'whole image used (no-crop)' if args.no_crop else f'no-face fallback used for {fallback}'}")

    per_image = pd.DataFrame({"path": names, "label": y})
    rows, cms = [], {}
    for short in args.models:
        model_id = MODELS.get(short, short)
        try:
            clf = DeepfakeClassifier(model_id)
        except Exception as exc:
            print(f"[skip] {short}: {exc}")
            continue
        probs = np.array(clf.predict_fake_prob(crops))
        clf.close()
        del clf
        gc.collect()

        pred = (probs >= args.threshold).astype(int)
        per_image[short] = probs.round(4)
        try:
            auc = roc_auc_score(y, probs)
        except ValueError:
            auc = float("nan")
        cms[short] = confusion_matrix(y, pred, labels=[0, 1])
        rows.append({
            "model": short,
            "accuracy": accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0),
            "recall(fake)": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0),
            "auc": auc,
            "mean_P(fake)|real": probs[y == 0].mean(),
            "mean_P(fake)|fake": probs[y == 1].mean(),
        })
        print(f"[done] {short}")

    if not rows:
        raise SystemExit("No model could be evaluated.")

    metrics = pd.DataFrame(rows).round(3)
    pd.set_option("display.width", 220)
    print(f"\nMetrics (threshold = {args.threshold}; positive class = fake)\n")
    print(metrics.to_string(index=False))

    out = Path("outputs")
    out.mkdir(exist_ok=True)
    metrics.to_csv(out / f"eval_metrics{suffix}.csv", index=False)
    per_image.to_csv(out / f"eval_per_image{suffix}.csv", index=False)

    # One confusion matrix per model in a single figure
    n = len(cms)
    cols = min(n, 3)
    nrows = (n + cols - 1) // cols
    fig, axes = plt.subplots(nrows, cols, figsize=(4 * cols, 3.8 * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (short, cm) in zip(axes.ravel(), cms.items()):
        ax.axis("on")
        ax.imshow(cm, cmap="Blues")
        ax.set_title(short, fontsize=10)
        ax.set_xticks([0, 1], ["Pred Real", "Pred Fake"])
        ax.set_yticks([0, 1], ["True Real", "True Fake"])
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, str(v), ha="center", va="center",
                    color="white" if v > cm.max() / 2 else "black", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / f"eval_confusion{suffix}.png", dpi=150)
    print(f"\nSaved: eval_metrics{suffix}.csv, eval_per_image{suffix}.csv, eval_confusion{suffix}.png in {out}")


if __name__ == "__main__":
    main()