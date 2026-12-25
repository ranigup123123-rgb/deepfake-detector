import streamlit as st

from src.classifier import DeepfakeClassifier
from src.faces import FaceCropper
from src.pipeline import analyze_image, draw_results, load_rgb_image, verdict

st.set_page_config(page_title="Deepfake Detector", page_icon="🕵️", layout="wide")


@st.cache_resource(show_spinner="Loading models (first run downloads ~350 MB)...")
def load_models():
    # Detect with a low threshold here; the sidebar slider filters afterwards
    return FaceCropper(min_confidence=0.5), DeepfakeClassifier()


st.title("🕵️ Deepfake Detection")
st.caption("Upload a photo. The app finds faces and estimates how likely each one is AI-manipulated.")

with st.sidebar:
    st.header("Settings")
    threshold = st.slider(
        "Fake threshold", 0.1, 0.9, 0.5, 0.05,
        help="Faces with P(fake) at or above this value are flagged as AI-Manipulated.",
    )
    min_face_conf = st.slider(
        "Face detection confidence", 0.5, 0.95, 0.7, 0.05,
        help="Raise this if background objects are wrongly detected as faces.",
    )
    max_faces = st.number_input("Max faces to analyze", 1, 10, 5)
    st.divider()
    st.caption("Model: prithivMLmods/Deep-Fake-Detector-v2-Model (ViT)")

cropper, clf = load_models()
st.sidebar.caption(f"Running on: {clf.device}")

uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"])

if uploaded is None:
    st.info("Upload a JPG, PNG or WEBP image to begin.")
    st.stop()

try:
    image = load_rgb_image(uploaded)
except Exception as exc:
    st.error(f"Could not read this image: {exc}")
    st.stop()

with st.spinner("Detecting faces and classifying..."):
    faces = analyze_image(image, cropper, clf, min_face_conf, int(max_faces))

if not faces:
    st.image(image, caption="Uploaded image", use_container_width=True)
    st.warning(
        "No face detected. Try a clearer, closer photo, "
        "or lower the face detection confidence in the sidebar."
    )
    st.stop()

# Overall verdict is driven by the most suspicious face
worst = max(f["fake_prob"] for f in faces)
label, _ = verdict(worst, threshold)

if label == "AI-Manipulated":
    st.error(f"**{label}**: most suspicious face has {worst * 100:.1f}% fake probability")
elif label == "Uncertain":
    st.warning(f"**{label}**: most suspicious face has {worst * 100:.1f}% fake probability")
else:
    st.success(f"**{label}**: highest fake probability is only {worst * 100:.1f}%")

left, right = st.columns(2)
with left:
    st.subheader("Original")
    st.image(image, use_container_width=True)
with right:
    st.subheader("Detected faces")
    st.image(draw_results(image, faces, threshold), use_container_width=True)

st.subheader(f"Per-face results ({len(faces)})")
cols = st.columns(min(len(faces), 4))
for i, face in enumerate(faces):
    p = face["fake_prob"]
    face_label, _ = verdict(p, threshold)
    with cols[i % len(cols)]:
        st.image(face["crop"], caption=f"Face #{i + 1}", use_container_width=True)
        st.metric("P(fake)", f"{p * 100:.1f}%", face_label, delta_color="off")
        st.progress(min(max(p, 0.0), 1.0))
        st.caption(f"Detection confidence: {face['score']:.2f}")

st.divider()
st.caption(
    "This is a probabilistic estimate from a model trained on a specific dataset. "
    "It can be wrong, especially on low-resolution, compressed or unfamiliar images, "
    "so do not treat it as proof."
)