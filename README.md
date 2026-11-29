<h1 align="center">🎭 Deepfake Video Detection</h1>
<p align="center"><b>Face-level deepfake detection on FaceForensics++ with transfer learning</b></p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white" />
  <img src="https://img.shields.io/badge/OpenCV-video-5C3EE8?logo=opencv&logoColor=white" />
  <img src="https://img.shields.io/badge/MTCNN-face%20detection-555555" />
  <img src="https://img.shields.io/badge/Team-project-6f42c1" />
</p>

<p align="center">
  <b>94.8% accuracy</b> · <b>0.989 ROC-AUC</b>: DenseNet121 on 2,000 validation face crops
</p>

<p align="center">
  <a href="https://deepfake-detector-sanskriti.streamlit.app"><img src="https://static.streamlit.io/badges/streamlit_badge_black_white.svg" alt="Open the live demo"/></a><br/>
  <b><a href="https://deepfake-detector-sanskriti.streamlit.app">▶ Try the live demo</a></b>: upload a short face video and see the per-frame scores
</p>

---

## Overview

Deepfake videos swap or re-enact faces, and they often leave subtle blending and texture artefacts around the face. This project:

1. samples frames from each video,
2. finds and crops the face with **MTCNN**,
3. classifies each face as real or fake with a CNN pre-trained on ImageNet and fine-tuned on FaceForensics++,
4. combines the per-frame predictions into a single verdict for the video.

As a team, we compared three backbones: **ResNet50, VGG19 and DenseNet121**.

### My contribution

- Built the **video preprocessing pipeline** with OpenCV: uniform frame sampling and resizing.
- Implemented **face detection and extraction** with MTCNN.
- **Trained and evaluated the DenseNet121 model** for the three-model comparison. The code and results in this repo are for that model.

*The Flask web app was built by another team member and is not included here.*

---

## 📊 Results: DenseNet121

Validation set: 2,000 face crops (1,000 real, 1,000 fake).

| Metric | Fake | Real |
|---|---|---|
| Precision | 0.954 | 0.941 |
| Recall | 0.940 | 0.955 |
| **Overall accuracy** | **94.75%** | |
| **ROC-AUC** | **0.989** | |

<p align="center">
  <img src="results/confusion_matrix.png" width="420" alt="Confusion matrix"/>
  <img src="results/roc_curve.png" width="420" alt="ROC curve"/>
</p>

### Training

The model was trained in two stages: 10 epochs with the DenseNet121 base frozen, then 5 epochs fine-tuning the last 50 layers at a lower learning rate (1e-5). The dip at epoch 10 is the start of fine-tuning. Blue is training and orange is validation.

<p align="center">
  <img src="results/accuracy.png" width="420" alt="Accuracy curve"/>
  <img src="results/loss.png" width="420" alt="Loss curve"/>
</p>

---

## 🧭 Pipeline

```mermaid
flowchart LR
    A[Video] --> B[Sample 8 frames<br/>extract_frames.py]
    B --> C[MTCNN face crop 224x224<br/>extract_faces.py]
    C --> D[DenseNet121 + dense head<br/>train_model.py]
    D --> E[Per-frame P fake]
    E --> F[Confidence-weighted vote<br/>video_predict.py]
    F --> G[REAL / FAKE]
```

| Step | Details |
|---|---|
| Frame sampling | 8 frames per video, evenly spaced across the clip and resized to 224×224 |
| Face extraction | MTCNN keeps the most confident face, up to 5,000 faces per class |
| Model | DenseNet121 (ImageNet weights) → GlobalAveragePooling → Dense(256) → Dropout(0.5) → sigmoid |
| Augmentation | Rotation, zoom, shifts, horizontal flip, brightness and Gaussian noise |
| Training | Adam, binary cross-entropy, early stopping, best checkpoint kept by validation accuracy |
| Video verdict | Every 10th frame is scored, frames with low confidence are ignored, and the average real and fake confidences are compared |

---

## 🚀 Usage

```bash
pip install -r requirements.txt
```

```
dataset/
├── real/   *.mp4
└── fake/   *.mp4
```

```bash
python src/extract_frames.py     # dataset/ -> frames/
python src/extract_faces.py      # frames/  -> faces/
python src/train_model.py        # faces/   -> outputs/metrics/ (model + plots + report)
python src/video_predict.py path/to/video.mp4
```

### Live demo

```bash
pip install -r demo/requirements.txt
streamlit run demo/streamlit_app.py
```

The live demo runs `demo/streamlit_app.py` on Streamlit Community Cloud with the trained model at `outputs/metrics/best_model.h5`. It samples 16 frames, shows every face crop with its P(fake), and uses the same voting rule as `video_predict.py`. Any short clips placed in `demo/examples/` appear as one-click examples.

---

## ⚠️ Limitations

- **Frame-level split:** train and validation are split by face image, not by video, so frames from the same video can appear in both sets. That makes the validation score optimistic. A split by video, plus testing on other datasets (e.g. Celeb-DF), would be the next step.
- **Single dataset:** the model has only seen FaceForensics++ manipulations, and deepfakes made with newer generators may look different.
- **One face per frame:** only the most confident face is checked.

---

## 🛠️ Tech stack

Python · TensorFlow/Keras · OpenCV · MTCNN · scikit-learn · Matplotlib/Seaborn

## 📁 Structure

```
deepfake-video-detection/
├── src/
│   ├── extract_frames.py   frame sampling
│   ├── extract_faces.py    MTCNN face extraction
│   ├── train_model.py      DenseNet121 training + evaluation
│   └── video_predict.py    video-level prediction
├── results/                confusion matrix, ROC curve, training curves
└── requirements.txt
```
