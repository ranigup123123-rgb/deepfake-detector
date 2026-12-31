import os
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from src.classifier import DeepfakeClassifier
from src.faces import FaceCropper
from src.pipeline import analyze_image, analyze_whole, draw_results, load_rgb_image, verdict
from src.video import analyze_video

st.set_page_config(page_title="Deepfake Detector", page_icon="🕵️", layout="wide")

MODEL_CHOICES = {
    "Smogy AI-image detector": "Smogy/SMOGY-Ai-images-detector",
    "Organika SDXL detector": "Organika/sdxl-detector",
    "prithiv Deep-Fake-Detector-v2 (face deepfakes)": "prithivMLmods/Deep-Fake-Detector-v2-Model",
}
MODE_CHOICES = {
    "Whole image": "whole",
    "Face crop": "crop",
}
IMAGE_TYPES = ["jpg", "jpeg", "png", "webp"]
VIDEO_TYPES = ["mp4", "mov", "avi", "mkv", "webm"]


@st.cache_resource(max_entries=1, show_spinner="Loading model (first run downloads it)...")
def load_classifier(model_id):
    # max_entries=1: switching models frees the previous one
    return DeepfakeClassifier(model_id)


@st.cache_resource(show_spinner=False)
def load_cropper(margin):
    return FaceCropper(min_confidence=0.5, margin=margin)


def show_verdict(label, text):
    if label == "AI-Manipulated":
        st.error(f"**{label}**: {text}")
    elif label == "Uncertain":
        st.warning(f"**{label}**: {text}")
    else:
        st.success(f"**{label}**: {text}")


def image_tab(cropper, clf, cfg):
    uploaded = st.file_uploader("Upload an image", type=IMAGE_TYPES, key="img_upload")
    if uploaded is None:
        st.info("Upload a JPG, PNG or WEBP image to begin.")
        return
    try:
        image = load_rgb_image(uploaded)
    except Exception as exc:
        st.error(f"Could not read this image: {exc}")
        return

    thr = cfg["threshold"]
    with st.spinner("Analyzing..."):
        if cfg["mode"] == "crop":
            faces = analyze_image(image, cropper, clf, cfg["min_face_conf"], cfg["max_faces"])
            p_whole = None
        else:
            p_whole, faces = analyze_whole(
                image, cropper, clf, cfg["min_face_conf"], cfg["require_face"]
            )

    no_face_msg = (
        "No face detected. Try a clearer, closer photo, "
        "or lower the face detection confidence in the sidebar."
    )

    if cfg["mode"] == "whole":
        if p_whole is None:
            st.image(image, use_container_width=True)
            st.warning(no_face_msg)
            return
        label, _ = verdict(p_whole, thr)
        show_verdict(label, f"fake probability of the whole image is {p_whole * 100:.1f}%")
        left, right = st.columns([2, 1])
        with left:
            st.image(image, use_container_width=True)
        with right:
            st.metric("P(fake)", f"{p_whole * 100:.1f}%", label, delta_color="off")
            st.progress(min(max(p_whole, 0.0), 1.0))
            st.caption(f"Faces detected: {len(faces)}")
        return

    if not faces:
        st.image(image, use_container_width=True)
        st.warning(no_face_msg)
        return

    worst = max(f["fake_prob"] for f in faces)
    label, _ = verdict(worst, thr)
    show_verdict(label, f"most suspicious face has {worst * 100:.1f}% fake probability")

    left, right = st.columns(2)
    with left:
        st.subheader("Original")
        st.image(image, use_container_width=True)
    with right:
        st.subheader("Detected faces")
        st.image(draw_results(image, faces, thr), use_container_width=True)

    st.subheader(f"Per-face results ({len(faces)})")
    cols = st.columns(min(len(faces), 4))
    for i, face in enumerate(faces):
        p = face["fake_prob"]
        face_label, _ = verdict(p, thr)
        with cols[i % len(cols)]:
            st.image(face["crop"], caption=f"Face #{i + 1}", use_container_width=True)
            st.metric("P(fake)", f"{p * 100:.1f}%", face_label, delta_color="off")
            st.progress(min(max(p, 0.0), 1.0))
            st.caption(f"Detection confidence: {face['score']:.2f}")


def video_tab(cropper, clf, cfg):
    uploaded = st.file_uploader("Upload a short video", type=VIDEO_TYPES, key="vid_upload")
    if uploaded is None:
        st.info("Upload a short video (MP4, MOV, AVI, MKV or WEBM). Frames are sampled evenly.")
        return

    thr = cfg["threshold"]
    suffix = Path(uploaded.name).suffix or ".mp4"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    try:
        tmp.write(uploaded.getbuffer())
        tmp.close()
        bar = st.progress(0.0, text="Analyzing frames...")
        records, info, summary = analyze_video(
            tmp.name, cropper, clf,
            num_frames=cfg["num_frames"], mode=cfg["mode"],
            min_face_conf=cfg["min_face_conf"], require_face=cfg["require_face"],
            threshold=thr,
            progress=lambda f: bar.progress(min(f, 1.0), text="Analyzing frames..."),
        )
        bar.empty()
    except Exception as exc:
        st.error(f"Could not analyze this video: {exc}")
        return
    finally:
        tmp.close()
        try:
            os.unlink(tmp.name)
        except OSError:
            pass

    st.caption(
        f"{info['total_frames']} frames, {info['fps']:.1f} fps. "
        f"Sampled {len(records)} frames evenly."
    )

    if summary is None:
        st.warning(
            "No face found in the sampled frames, so nothing was scored. "
            "Try a video where a face is clearly visible, or lower the face detection confidence."
        )
        return

    # The median is used for the verdict because one noisy frame cannot flip it
    label, _ = verdict(summary["median"], thr)
    show_verdict(
        label,
        f"median P(fake) over {summary['n']} scored frames is {summary['median'] * 100:.1f}%",
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Frames scored", f"{summary['n']}/{len(records)}")
    c2.metric("Median P(fake)", f"{summary['median'] * 100:.1f}%")
    c3.metric("Mean P(fake)", f"{summary['mean'] * 100:.1f}%")
    c4.metric("Max P(fake)", f"{summary['max'] * 100:.1f}%")
    c5.metric("Frames flagged", f"{summary['flagged_frac'] * 100:.0f}%")

    st.subheader("P(fake) over the video")
    chart = pd.DataFrame({
        "frame": [r["frame"] for r in records],
        "P(fake)": [r["p_fake"] for r in records],
        "Threshold": thr,
    }).set_index("frame")
    st.line_chart(chart)
    st.caption("Gaps in the line are frames where no face was found.")

    def caption(r):
        if r["p_fake"] is None:
            return f"frame {r['frame']}: not scored (no face)"
        return f"frame {r['frame']}: {r['p_fake'] * 100:.0f}% fake"

    scored = sorted((r for r in records if r["p_fake"] is not None),
                    key=lambda r: r["p_fake"], reverse=True)
    st.subheader("Most suspicious frames")
    top = scored[:4]
    cols = st.columns(len(top))
    for col, r in zip(cols, top):
        col.image(r["thumb"], caption=caption(r), use_container_width=True)

    with st.expander("All sampled frames"):
        cols = st.columns(4)
        for i, r in enumerate(records):
            cols[i % 4].image(r["thumb"], caption=caption(r), use_container_width=True)


# ---------------------------------------------------------------- page layout
st.title("🕵️ Deepfake Detection")
st.caption("Upload a photo or a short video and get an estimate of how likely it is AI-manipulated.")

with st.sidebar:
    st.header("Settings")
    model_name = st.selectbox("Model", list(MODEL_CHOICES))
    mode_name = st.radio(
        "Analysis mode", list(MODE_CHOICES),
        help="Whole image scored best for Smogy and Organika in our tests. "
             "Face crop suits the prithiv face-deepfake model.",
    )
    mode = MODE_CHOICES[mode_name]
    margin = 0.25
    if mode == "crop":
        margin = st.slider("Crop margin around face", 0.1, 1.5, 0.25, 0.05)
    threshold = st.slider(
        "Fake threshold", 0.1, 0.9, 0.5, 0.05,
        help="Scores at or above this value are flagged as AI-Manipulated.",
    )
    min_face_conf = st.slider(
        "Face detection confidence", 0.5, 0.95, 0.7, 0.05,
        help="Raise this if background objects are wrongly detected as faces.",
    )
    require_face = True
    if mode == "whole":
        require_face = st.checkbox(
            "Only score media that contains a face", value=True,
            help="Face detection is used to confirm that a face is present.",
        )
    max_faces = st.number_input("Max faces per image (face crop mode)", 1, 10, 5)
    num_frames = st.slider("Frames sampled from a video", 8, 48, 16, 4)
    st.divider()

try:
    clf = load_classifier(MODEL_CHOICES[model_name])
except Exception as exc:
    st.error(f"Could not load the model: {exc}")
    st.stop()
cropper = load_cropper(round(float(margin), 2))
st.sidebar.caption(f"Running on: {clf.device}")

cfg = {
    "mode": mode,
    "threshold": threshold,
    "min_face_conf": min_face_conf,
    "require_face": require_face,
    "max_faces": int(max_faces),
    "num_frames": int(num_frames),
}

tab_img, tab_vid = st.tabs(["🖼️ Image", "🎬 Video"])
with tab_img:
    image_tab(cropper, clf, cfg)
with tab_vid:
    video_tab(cropper, clf, cfg)

st.divider()
st.caption(
    "This is a probabilistic estimate from pre-trained models. It can be wrong, especially on "
    "new AI generators, low-resolution or compressed media, so do not treat it as proof."
) 