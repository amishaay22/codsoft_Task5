"""
detect_faces.py
-----------------
Face DETECTION (no identity, just "is there a face and where") using
OpenCV's Haar Cascade classifier — fast, dependency-light, works on CPU,
no model download required (the cascade ships inside opencv-python).

Usage:
    python detect_faces.py --image path/to/photo.jpg
    python detect_faces.py --video path/to/video.mp4
    python detect_faces.py --webcam
"""

import argparse
import cv2
import os

FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def detect_faces_in_frame(frame, scale_factor=1.1, min_neighbors=5, min_size=(30, 30)):
    """Returns (annotated_frame, list_of_boxes[(x, y, w, h)])."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)  # improves detection in uneven lighting

    boxes = FACE_CASCADE.detectMultiScale(
        gray, scaleFactor=scale_factor, minNeighbors=min_neighbors, minSize=min_size
    )

    annotated = frame.copy()
    for (x, y, w, h) in boxes:
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(annotated, "Face", (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 0), 2)
    return annotated, boxes


def run_on_image(path, output=None):
    frame = cv2.imread(path)
    if frame is None:
        raise FileNotFoundError(f"Could not read image: {path}")

    annotated, boxes = detect_faces_in_frame(frame)
    print(f"Detected {len(boxes)} face(s) in {path}")

    output = output or _default_output_path(path)
    cv2.imwrite(output, annotated)
    print(f"Saved annotated image -> {output}")
    return boxes


def run_on_video(path, output=None):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    output = output or _default_output_path(path)
    writer = cv2.VideoWriter(output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    frame_count, total_faces = 0, 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        annotated, boxes = detect_faces_in_frame(frame)
        writer.write(annotated)
        frame_count += 1
        total_faces += len(boxes)

    cap.release()
    writer.release()
    print(f"Processed {frame_count} frames, {total_faces} face detections total.")
    print(f"Saved annotated video -> {output}")


def run_on_webcam():
    cap = cv2.VideoCapture(0)
    print("Press 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        annotated, _ = detect_faces_in_frame(frame)
        cv2.imshow("Face Detection (press q to quit)", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


def _default_output_path(path):
    base, ext = os.path.splitext(path)
    return f"{base}_detected{ext}"


def main():
    parser = argparse.ArgumentParser(description="Detect faces in an image, video, or webcam feed.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", help="Path to an image file")
    group.add_argument("--video", help="Path to a video file")
    group.add_argument("--webcam", action="store_true", help="Use the live webcam feed")
    parser.add_argument("--output", help="Where to save the annotated image/video")
    args = parser.parse_args()

    if args.image:
        run_on_image(args.image, args.output)
    elif args.video:
        run_on_video(args.video, args.output)
    else:
        run_on_webcam()


if __name__ == "__main__":
    main()
