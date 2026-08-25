# Task 5 — Face Detection & Recognition 

Detects faces in images/video/webcam, and optionally **identifies** them
against a small enrolled dataset. Two recognition backends are included so
you can pick speed vs. accuracy:

| File | Purpose |
|---|---|
| `detect_faces.py` | **Detection only** — Haar Cascade, works on images, video files, or live webcam. No training/dataset needed. |
| `collect_faces.py` | Builds a labeled `dataset/<Name>/*.jpg` folder from webcam captures or existing photos (auto-crops the face). |
| `train_recognizer.py` | Trains an **LBPH** recognizer (fast, CPU-only, few images needed) on the labeled dataset. |
| `recognize_faces.py` | Detects **and identifies** faces using the trained LBPH model. |
| `recognize_faces_deep.py` | Optional upgrade: **deep embedding recognition** (FaceNet-style 128-d embeddings via `face_recognition`/dlib) — more robust to pose/lighting than LBPH, as suggested in the task brief (FaceNet/ArcFace). |

## Quick start

### 1. Just detect faces (no training required)
```bash
pip install opencv-contrib-python
python detect_faces.py --image path/to/photo.jpg
python detect_faces.py --webcam
```

### 2. Detect AND recognize specific people
```bash
# Step 1: collect ~20-30 face samples per person
python collect_faces.py --name Alice --webcam --num_samples 30
python collect_faces.py --name Bob --webcam --num_samples 30
#   (or import from existing photos: --from_folder path/to/photos)

# Step 2: train the recognizer
python train_recognizer.py --dataset dataset --output trainer/recognizer.yml

# Step 3: recognize
python recognize_faces.py --image path/to/group_photo.jpg
python recognize_faces.py --webcam
```

## Option B — Deep embedding recognition (FaceNet-style, higher accuracy)
```bash
pip install face_recognition        # requires dlib -- see requirements.txt notes
python recognize_faces_deep.py --enroll dataset --output embeddings.pkl
python recognize_faces_deep.py --image path/to/photo.jpg --embeddings embeddings.pkl
```
This uses dlib's ResNet face-embedding model (trained the same way as
FaceNet — 128-d vectors, triplet loss) instead of LBPH: rather than a
classifier, each face becomes a point in embedding space, and identity is
decided by nearest-neighbour distance to enrolled reference embeddings.
Swap in `insightface` (ArcFace embeddings) for even higher accuracy at
larger scale — same enroll → embed → nearest-neighbour pattern.

## How detection works
Haar Cascade (`haarcascade_frontalface_default.xml`, bundled with OpenCV)
slides a set of edge/line/rectangle feature detectors across the image at
multiple scales; a cascade of increasingly strict classifiers quickly
rejects non-face regions so only real face candidates survive to the final
stage. It's fast and needs no GPU, though it's less robust to extreme
angles/occlusion than a deep detector (e.g. MTCNN / RetinaFace) — swap in
`mtcnn` or a `dlib` CNN detector as a drop-in upgrade if needed.

## How LBPH recognition works
For each face, the image is divided into cells; each cell's Local Binary
Pattern histogram (a simple local-texture descriptor) is computed and all
histograms are concatenated into one feature vector per face. A new face is
identified by finding the closest training-set histogram (chi-square
distance) — OpenCV reports this as a "confidence" score where **lower =
better match**; `recognize_faces.py` inverts it into an intuitive 0–100%
and calls anything above `CONFIDENCE_THRESHOLD` "Unknown".

## Notes
- LBPH needs a real, varied dataset per person (different angles/lighting)
  to generalize; more samples = better accuracy.
- `dataset/` and `trainer/` are left empty (with `.gitkeep`) — populate them
  by running `collect_faces.py` then `train_recognizer.py`.
