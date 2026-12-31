import numpy as np
from PIL import Image

from src.frames import extract_frames
from src.pipeline import draw_results

THUMB_SIZE = 480


def aggregate(scores, threshold=0.5):
    """Summarize per-frame P(fake) values. Returns None when there are no scores."""
    if not scores:
        return None
    arr = np.asarray(scores, dtype=float)
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "max": float(arr.max()),
        "flagged_frac": float((arr >= threshold).mean()),
    }


def analyze_video(path, cropper, clf, num_frames=16, mode="whole",
                  min_face_conf=0.7, require_face=True, threshold=0.5, progress=None):
    """Sample frames, detect faces, score them and aggregate over time.

    mode "crop":  score the largest face crop of each frame
    mode "whole": score the whole frame (face detection only confirms a face exists)

    Returns (records, info, summary). Each record has: frame, time_s,
    has_face, p_fake (or None) and thumb (PIL image, boxed in crop mode).
    """
    items, info = extract_frames(path, num_frames)
    fps = info["fps"]
    records, inputs, owners = [], [], []

    for n, (idx, rgb) in enumerate(items):
        pil = Image.fromarray(rgb)
        faces = [f for f in cropper.detect(rgb) if f["score"] >= min_face_conf]
        rec = {
            "frame": idx,
            "time_s": (idx / fps) if fps else None,
            "has_face": bool(faces),
            "p_fake": None,
            "_pil": pil,
            "_face": faces[0] if faces else None,
        }
        if mode == "crop":
            if faces:
                inputs.append(faces[0]["crop"])
                owners.append(len(records))
        elif faces or not require_face:
            inputs.append(pil)
            owners.append(len(records))
        records.append(rec)
        if progress:
            progress(0.8 * (n + 1) / len(items))

    if inputs:
        for owner, p in zip(owners, clf.predict_fake_prob(inputs)):
            records[owner]["p_fake"] = float(p)

    for rec in records:
        pil = rec.pop("_pil")
        face = rec.pop("_face")
        if mode == "crop" and face is not None and rec["p_fake"] is not None:
            pil = draw_results(pil, [dict(face, fake_prob=rec["p_fake"])], threshold)
        pil.thumbnail((THUMB_SIZE, THUMB_SIZE))
        rec["thumb"] = pil
    if progress:
        progress(1.0)

    scores = [r["p_fake"] for r in records if r["p_fake"] is not None]
    return records, info, aggregate(scores, threshold)