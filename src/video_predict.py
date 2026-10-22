"""
Predict whether a video is REAL or FAKE with the trained DenseNet121 model.

    python src/video_predict.py path/to/video.mp4

Every FRAME_SKIP-th frame is processed exactly like the training data:
  frame -> RGB -> MTCNN face crop -> 224x224 -> /255 -> model
The model outputs P(real), because Keras orders the class folders alphabetically (fake = 0, real = 1).
Only confident frames vote; the video verdict compares the average fake and real confidence.
"""
import argparse
import os

import cv2
import numpy as np
from mtcnn import MTCNN
from tensorflow.keras.models import load_model

# -----------------------------
# PATHS
# -----------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "outputs", "metrics", "best_model.h5")

# -----------------------------
# PARAMETERS
# -----------------------------
IMG_SIZE = 224
FRAME_SKIP = 10

FAKE_THRESHOLD = 0.75   # a frame counts as fake only if P(fake) > 0.75
REAL_THRESHOLD = 0.25   # a frame counts as real only if P(fake) < 0.25
MIN_CONFIDENCE = 0.6    # ignore weak predictions

model = load_model(MODEL_PATH)
detector = MTCNN()


def face_crop(frame_bgr):
    """Same face crop as extract_faces.py, returned as an RGB array scaled to 0..1 (or None)."""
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
    face = cv2.resize(face, (IMG_SIZE, IMG_SIZE)) / 255.0
    return np.expand_dims(face, axis=0)


def predict_video(video_path):
    cap = cv2.VideoCapture(video_path)
    fake_scores, real_scores = [], []
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_count % FRAME_SKIP == 0:
            x = face_crop(frame)
            if x is not None:
                p_real = float(model.predict(x, verbose=0)[0][0])
                p_fake = 1.0 - p_real
                confidence = abs(p_fake - 0.5) * 2      # 0 = uncertain, 1 = certain
                if confidence >= MIN_CONFIDENCE:
                    if p_fake > FAKE_THRESHOLD:
                        fake_scores.append(p_fake)
                    elif p_fake < REAL_THRESHOLD:
                        real_scores.append(1.0 - p_fake)
        frame_count += 1
    cap.release()

    if not fake_scores and not real_scores:
        return "UNCERTAIN", 0.0, 0, 0

    avg_fake = float(np.mean(fake_scores)) if fake_scores else 0.0
    avg_real = float(np.mean(real_scores)) if real_scores else 0.0
    if avg_fake > avg_real:
        return "FAKE", avg_fake, len(fake_scores), len(real_scores)
    return "REAL", avg_real, len(fake_scores), len(real_scores)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Deepfake video detection")
    ap.add_argument("video", help="path to a video file")
    args = ap.parse_args()

    result, confidence, n_fake, n_real = predict_video(args.video)
    print(f"\nPrediction : {result}")
    print(f"Confidence : {confidence:.2f}")
    print(f"Frames voting fake / real: {n_fake} / {n_real}")
