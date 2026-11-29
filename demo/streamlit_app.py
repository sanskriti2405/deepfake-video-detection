"""
Deepfake Video Detection live demo (Streamlit).

    pip install -r demo/requirements.txt
    streamlit run demo/streamlit_app.py

Needs the trained DenseNet121 model at outputs/metrics/best_model.h5 (made by src/train_model.py).
Deploy for free on Streamlit Community Cloud: main file path `demo/streamlit_app.py`.

Same pipeline as src/video_predict.py: frame -> RGB -> MTCNN face crop -> 224x224 -> /255 -> model,
then only confident frames vote and the verdict compares the average fake and real confidence.
"""
import os
import tempfile

import cv2
import numpy as np
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(ROOT, "outputs", "metrics", "best_model.h5")
EXAMPLES_DIR = os.path.join(ROOT, "demo", "examples")
IMG_SIZE = 224
N_FRAMES = 16           # frames sampled evenly across the clip (keeps the free CPU demo fast)
FAKE_THRESHOLD = 0.75
REAL_THRESHOLD = 0.25
MIN_CONFIDENCE = 0.6

st.set_page_config(page_title="Deepfake Video Detection", page_icon="🎭", layout="wide")


@st.cache_resource(show_spinner="Loading DenseNet121 and the MTCNN face detector…")
def load():
    from mtcnn import MTCNN
    from tensorflow.keras.models import load_model
    return load_model(MODEL_PATH, compile=False), MTCNN()


def sample_frames(path, n=N_FRAMES):
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    idx = np.linspace(0, max(total - 1, 0), num=min(n, max(total, 1))).astype(int) if total else []
    frames = []
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = cap.read()
        if ok:
            frames.append(frame)
    cap.release()
    return frames


def face_crop(detector, frame_bgr):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    try:
        results = detector.detect_faces(rgb)
    except Exception:
        return None
    if not results:
        return None
    x, y, w, h = results[0]["box"]
    x, y = max(0, x), max(0, y)
    face = rgb[y:y + h, x:x + w]
    if face.size == 0:
        return None
    return cv2.resize(face, (IMG_SIZE, IMG_SIZE))


def analyse(path):
    model, detector = load()
    faces, probs = [], []
    for frame in sample_frames(path):
        face = face_crop(detector, frame)
        if face is None:
            continue
        p_real = float(model.predict(np.expand_dims(face / 255.0, axis=0), verbose=0)[0][0])
        faces.append(face)
        probs.append(1.0 - p_real)       # model outputs P(real): Keras orders folders alphabetically (fake=0, real=1)
    fake_votes = [p for p in probs if abs(p - 0.5) * 2 >= MIN_CONFIDENCE and p > FAKE_THRESHOLD]
    real_votes = [1 - p for p in probs if abs(p - 0.5) * 2 >= MIN_CONFIDENCE and p < REAL_THRESHOLD]
    if not fake_votes and not real_votes:
        verdict, conf = "UNCERTAIN", 0.0
    elif (np.mean(fake_votes) if fake_votes else 0) > (np.mean(real_votes) if real_votes else 0):
        verdict, conf = "FAKE", float(np.mean(fake_votes))
    else:
        verdict, conf = "REAL", float(np.mean(real_votes))
    return verdict, conf, faces, probs, len(fake_votes), len(real_votes)


st.title("🎭 Deepfake Video Detection")
st.markdown("Upload a short video of a face. The app samples frames, crops the face with **MTCNN**, scores each "
            "face with a **DenseNet121** fine-tuned on FaceForensics++ (94.8% accuracy, 0.989 ROC-AUC on 2,000 "
            "validation faces), and combines the frames into one verdict.")
st.caption("[GitHub](https://github.com/sanskriti2405/deepfake-video-detection) · team project; "
           "this demo runs my DenseNet121 model")

if not os.path.exists(MODEL_PATH):
    st.error("Model file `outputs/metrics/best_model.h5` is missing. Train it with `src/train_model.py` "
             "and commit it to the repo.")
    st.stop()

examples = sorted(f for f in os.listdir(EXAMPLES_DIR) if f.lower().endswith((".mp4", ".mov", ".avi", ".webm")))
options = (["Try an example"] if examples else []) + ["Upload my own"]
source = st.radio("Video", options, horizontal=True)
path = None
if source == "Try an example":
    path = os.path.join(EXAMPLES_DIR, st.selectbox("Example", examples))
else:
    up = st.file_uploader("Short video with one clearly visible face (MP4, under 30 s)",
                          type=["mp4", "mov", "avi", "webm"])
    if up is not None:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(up.name)[1])
        tmp.write(up.read())
        tmp.close()
        path = tmp.name

if path:
    st.video(path)
    if st.button("Analyse video", type="primary"):
        with st.spinner(f"Checking {N_FRAMES} frames…"):
            verdict, conf, faces, probs, n_fake, n_real = analyse(path)
        if verdict == "FAKE":
            st.error(f"🔴 **FAKE**, confidence {conf:.0%}")
        elif verdict == "REAL":
            st.success(f"🟢 **REAL**, confidence {conf:.0%}")
        else:
            st.warning("🟠 **UNCERTAIN**: no face, or no frame was confident enough to vote.")
        st.caption(f"Faces found in {len(faces)} of {N_FRAMES} sampled frames · "
                   f"confident frames voting fake / real: {n_fake} / {n_real}")
        if faces:
            st.subheader("Per-frame face scores")
            cols = st.columns(8)
            for i, (face, p) in enumerate(zip(faces, probs)):
                cols[i % 8].image(face, caption=f"P(fake) {p:.2f}", width="stretch")
        st.caption("Trained on FaceForensics++ face crops, so it works best on frontal, well-lit faces and can be "
                   "fooled by deepfake methods it never saw.")
