import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

MAX_SIDE = 1600  # downscale very large photos for speed

GREEN = (46, 160, 67)
AMBER = (219, 148, 0)
RED = (215, 58, 73)


def load_rgb_image(file_or_path):
    """Open an image, fix EXIF rotation, convert to RGB and cap its size."""
    img = Image.open(file_or_path)
    img = ImageOps.exif_transpose(img).convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    return img


def verdict(p_fake, threshold=0.5, uncertain_margin=0.2):
    """Map a fake probability to (label, color).

    p >= threshold                       -> AI-Manipulated
    threshold - margin <= p < threshold  -> Uncertain
    otherwise                            -> Real
    """
    if p_fake >= threshold:
        return "AI-Manipulated", RED
    if p_fake >= threshold - uncertain_margin:
        return "Uncertain", AMBER
    return "Real", GREEN


def analyze_image(pil_img, cropper, clf, min_face_conf=0.7, max_faces=5):
    """Detect faces and score each one.

    Returns a list of dicts: {"box", "score", "crop", "fake_prob"}.
    The list is empty when no face passes the detection confidence.
    """
    rgb = np.array(pil_img)
    faces = [f for f in cropper.detect(rgb) if f["score"] >= min_face_conf]
    faces = faces[:max_faces]
    if not faces:
        return []
    probs = clf.predict_fake_prob([f["crop"] for f in faces])
    for face, p in zip(faces, probs):
        face["fake_prob"] = float(p)
    return faces


def _font(size):
    try:
        return ImageFont.load_default(size=size)  # Pillow >= 10.1
    except TypeError:
        return ImageFont.load_default()


def draw_results(pil_img, faces, threshold=0.5):
    """Return a copy of the image with a colored box and score on each face."""
    img = pil_img.copy()
    draw = ImageDraw.Draw(img)
    line_w = max(3, img.width // 250)
    font = _font(max(14, img.width // 45))
    for i, face in enumerate(faces, 1):
        x1, y1, x2, y2 = face["box"]
        _, color = verdict(face["fake_prob"], threshold)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line_w)
        text = f"#{i}  {face['fake_prob'] * 100:.0f}% fake"
        tb = draw.textbbox((x1 + line_w, y1 + line_w), text, font=font)
        draw.rectangle(tb, fill=color)
        draw.text((x1 + line_w, y1 + line_w), text, fill=(255, 255, 255), font=font)
    return img
def analyze_whole(pil_img, cropper, clf, min_face_conf=0.7, require_face=True):
    """Score the whole image with one P(fake).

    Face detection is only used to confirm that a face exists.
    Returns (p_fake or None, detected_faces). p_fake is None when
    require_face is True and no face was found.
    """
    faces = [f for f in cropper.detect(np.array(pil_img)) if f["score"] >= min_face_conf]
    if require_face and not faces:
        return None, faces
    return float(clf.predict_fake_prob([pil_img])[0]), faces