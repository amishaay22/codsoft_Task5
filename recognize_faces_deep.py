"""
recognize_faces_deep.py
--------------------------
OPTIONAL upgrade path mentioned in the brief: recognition using deep
embeddings instead of LBPH. Uses the `face_recognition` library, which
wraps a dlib ResNet trained in the same style as FaceNet (128-d embeddings,
triplet loss) -- much more robust to lighting/pose/expression than LBPH,
at the cost of a heavier install (dlib) and slower CPU inference.

Workflow is embedding-based rather than classifier-based:
    1. Compute a 128-d embedding for one or more reference photos per person
       ("enrollment").
    2. For a new face, compute its embedding and compare (Euclidean
       distance) against every enrolled embedding; the closest match under
       a distance threshold is the identity.

Usage:
    # Enroll reference photos (folder per person, like dataset/Alice/*.jpg)
    python recognize_faces_deep.py --enroll dataset --output embeddings.pkl

    # Recognize faces in a new image
    python recognize_faces_deep.py --image path/to/photo.jpg --embeddings embeddings.pkl

Install:
    pip install face_recognition
    (this pulls in dlib -- on some systems you'll need cmake + a C++
    compiler installed first; see README.md)
"""

import argparse
import os
import pickle

import face_recognition
import numpy as np
from PIL import Image, ImageDraw

DISTANCE_THRESHOLD = 0.6  # lower = stricter match; 0.6 is face_recognition's default


def enroll(dataset_dir, output_path):
    embeddings = {}  # name -> list of 128-d vectors
    for person in sorted(os.listdir(dataset_dir)):
        person_dir = os.path.join(dataset_dir, person)
        if not os.path.isdir(person_dir):
            continue
        vectors = []
        for fname in os.listdir(person_dir):
            path = os.path.join(person_dir, fname)
            image = face_recognition.load_image_file(path)
            encs = face_recognition.face_encodings(image)
            if encs:
                vectors.append(encs[0])
        if vectors:
            embeddings[person] = vectors
            print(f"Enrolled {person}: {len(vectors)} reference embedding(s)")

    with open(output_path, "wb") as f:
        pickle.dump(embeddings, f)
    print(f"Saved embeddings -> {output_path}")


def recognize(image_path, embeddings_path, output=None):
    with open(embeddings_path, "rb") as f:
        known = pickle.load(f)

    known_names, known_vectors = [], []
    for name, vectors in known.items():
        for v in vectors:
            known_names.append(name)
            known_vectors.append(v)
    known_vectors = np.array(known_vectors)

    image = face_recognition.load_image_file(image_path)
    locations = face_recognition.face_locations(image)
    encodings = face_recognition.face_encodings(image, locations)

    pil_image = Image.fromarray(image)
    draw = ImageDraw.Draw(pil_image)

    for (top, right, bottom, left), face_encoding in zip(locations, encodings):
        distances = np.linalg.norm(known_vectors - face_encoding, axis=1) if len(known_vectors) else np.array([])
        name = "Unknown"
        if len(distances):
            best_idx = int(np.argmin(distances))
            if distances[best_idx] < DISTANCE_THRESHOLD:
                name = known_names[best_idx]

        color = "lime" if name != "Unknown" else "red"
        draw.rectangle(((left, top), (right, bottom)), outline=color, width=3)
        draw.text((left, top - 15), name, fill=color)
        print(f"  {name}  (box: top={top}, right={right}, bottom={bottom}, left={left})")

    del draw
    output = output or (os.path.splitext(image_path)[0] + "_deep_recognized.jpg")
    pil_image.save(output)
    print(f"Saved annotated image -> {output}")


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--enroll", help="Dataset folder to build embeddings from")
    group.add_argument("--image", help="Image to recognize faces in")
    parser.add_argument("--output", help="Where to save embeddings.pkl (enroll mode) or annotated image")
    parser.add_argument("--embeddings", default="embeddings.pkl", help="Path to saved embeddings (recognize mode)")
    args = parser.parse_args()

    if args.enroll:
        enroll(args.enroll, args.output or "embeddings.pkl")
    else:
        recognize(args.image, args.embeddings, args.output)


if __name__ == "__main__":
    main()
