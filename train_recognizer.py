"""
train_recognizer.py
---------------------
Trains an LBPH (Local Binary Patterns Histograms) face recognizer on the
labeled dataset built by collect_faces.py:

    dataset/
        Alice/*.jpg
        Bob/*.jpg
        ...

LBPH is lightweight, trains in seconds on CPU, and needs only a handful of
images per person -- a good fit for a small internship-project dataset.
(See README.md for how to swap this out for a deep embedding model like
FaceNet/ArcFace for higher accuracy at larger scale.)

Usage:
    python train_recognizer.py --dataset dataset --output trainer/recognizer.yml
"""

import argparse
import os
import json

import cv2
import numpy as np


def load_dataset(dataset_dir, size=(200, 200)):
    faces, labels = [], []
    label_map = {}  # int_label -> name

    people = sorted(d for d in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, d)))
    for label_id, person in enumerate(people):
        label_map[label_id] = person
        person_dir = os.path.join(dataset_dir, person)
        for fname in os.listdir(person_dir):
            img = cv2.imread(os.path.join(person_dir, fname), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img = cv2.resize(img, size)
            faces.append(img)
            labels.append(label_id)

    return faces, np.array(labels), label_map


def train(dataset_dir, output_path, labels_path):
    faces, labels, label_map = load_dataset(dataset_dir)
    if len(faces) == 0:
        raise RuntimeError(f"No training images found under {dataset_dir}. Run collect_faces.py first.")

    print(f"Training on {len(faces)} images across {len(label_map)} people: {list(label_map.values())}")

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, labels)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    recognizer.write(output_path)

    with open(labels_path, "w") as f:
        json.dump(label_map, f, indent=2)

    print(f"Saved model -> {output_path}")
    print(f"Saved label map -> {labels_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="dataset")
    parser.add_argument("--output", default="trainer/recognizer.yml")
    parser.add_argument("--labels", default="trainer/labels.json")
    args = parser.parse_args()
    train(args.dataset, args.output, args.labels)


if __name__ == "__main__":
    main()
