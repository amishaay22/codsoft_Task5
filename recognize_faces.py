"""
recognize_faces.py
---------------------
Detects faces (Haar cascade) and IDENTIFIES them (LBPH recognizer trained
by train_recognizer.py). Lower "confidence" from OpenCV's LBPH = better
match; we invert/threshold it into an intuitive 0-100% score.

Usage:
    python recognize_faces.py --image path/to/photo.jpg
    python recognize_faces.py --webcam
"""

import argparse
import json
import os

import cv2

from detect_faces import FACE_CASCADE

# LBPH confidence: lower = more confident match. Above this, call it "Unknown".
CONFIDENCE_THRESHOLD = 75


def load_model(model_path, labels_path):
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(model_path)
    with open(labels_path) as f:
        label_map = {int(k): v for k, v in json.load(f).items()}
    return recognizer, label_map


def recognize_frame(frame, recognizer, label_map, size=(200, 200)):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    boxes = FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

    annotated = frame.copy()
    results = []
    for (x, y, w, h) in boxes:
        face = cv2.resize(gray[y:y + h, x:x + w], size)
        label_id, confidence = recognizer.predict(face)

        if confidence <= CONFIDENCE_THRESHOLD:
            name = label_map.get(label_id, "Unknown")
            match_pct = round(max(0, 100 - confidence), 1)
        else:
            name, match_pct = "Unknown", round(max(0, 100 - confidence), 1)

        results.append((name, match_pct, (x, y, w, h)))

        color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
        label_text = f"{name} ({match_pct}%)"
        cv2.putText(annotated, label_text, (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    return annotated, results


def run_on_image(path, recognizer, label_map, output=None):
    frame = cv2.imread(path)
    if frame is None:
        raise FileNotFoundError(f"Could not read image: {path}")

    annotated, results = recognize_frame(frame, recognizer, label_map)
    for name, pct, box in results:
        print(f"  {name}: {pct}% confidence at {box}")

    base, ext = os.path.splitext(path)
    output = output or f"{base}_recognized{ext}"
    cv2.imwrite(output, annotated)
    print(f"Saved annotated image -> {output}")


def run_on_webcam(recognizer, label_map):
    cap = cv2.VideoCapture(0)
    print("Press 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        annotated, _ = recognize_frame(frame, recognizer, label_map)
        cv2.imshow("Face Recognition (press q to quit)", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image")
    group.add_argument("--webcam", action="store_true")
    parser.add_argument("--model", default="trainer/recognizer.yml")
    parser.add_argument("--labels", default="trainer/labels.json")
    parser.add_argument("--output")
    args = parser.parse_args()

    recognizer, label_map = load_model(args.model, args.labels)

    if args.image:
        run_on_image(args.image, recognizer, label_map, args.output)
    else:
        run_on_webcam(recognizer, label_map)


if __name__ == "__main__":
    main()
