"""
collect_faces.py
------------------
Helper to build the labeled training set expected by train_recognizer.py:

    dataset/
        Alice/
            0.jpg
            1.jpg
            ...
        Bob/
            0.jpg
            ...

Usage:
    # Capture ~30 face crops of "Alice" from the webcam
    python collect_faces.py --name Alice --webcam --num_samples 30

    # Or import cropped faces from a folder of existing photos
    python collect_faces.py --name Bob --from_folder path/to/bobs_photos
"""

import argparse
import os
import cv2

from detect_faces import FACE_CASCADE

DATASET_DIR = "dataset"


def crop_largest_face(gray_frame):
    boxes = FACE_CASCADE.detectMultiScale(gray_frame, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    if len(boxes) == 0:
        return None
    x, y, w, h = max(boxes, key=lambda b: b[2] * b[3])  # largest face
    return gray_frame[y:y + h, x:x + w]


def collect_from_webcam(name, num_samples=30, size=(200, 200)):
    person_dir = os.path.join(DATASET_DIR, name)
    os.makedirs(person_dir, exist_ok=True)

    cap = cv2.VideoCapture(0)
    print("Look at the camera. Capturing... press 'q' to stop early.")
    count = 0
    while count < num_samples:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        face = crop_largest_face(gray)
        if face is not None:
            face_resized = cv2.resize(face, size)
            cv2.imwrite(os.path.join(person_dir, f"{count}.jpg"), face_resized)
            count += 1
            cv2.putText(frame, f"Captured {count}/{num_samples}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow("Collecting faces (press q to stop)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"Saved {count} face samples for '{name}' -> {person_dir}")


def collect_from_folder(name, folder, size=(200, 200)):
    person_dir = os.path.join(DATASET_DIR, name)
    os.makedirs(person_dir, exist_ok=True)

    count = 0
    for fname in sorted(os.listdir(folder)):
        path = os.path.join(folder, fname)
        frame = cv2.imread(path)
        if frame is None:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        face = crop_largest_face(gray)
        if face is not None:
            face_resized = cv2.resize(face, size)
            cv2.imwrite(os.path.join(person_dir, f"{count}.jpg"), face_resized)
            count += 1

    print(f"Saved {count} face samples for '{name}' -> {person_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="Person's name / label")
    parser.add_argument("--webcam", action="store_true")
    parser.add_argument("--from_folder", help="Folder of existing photos to crop faces from")
    parser.add_argument("--num_samples", type=int, default=30)
    args = parser.parse_args()

    if args.webcam:
        collect_from_webcam(args.name, args.num_samples)
    elif args.from_folder:
        collect_from_folder(args.name, args.from_folder)
    else:
        raise SystemExit("Provide either --webcam or --from_folder")


if __name__ == "__main__":
    main()
