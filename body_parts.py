"""Local MediaPipe detectors for labels missing from the COCO object model."""

import hashlib
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import cv2
import numpy as np

MODELS = {
    "face": (
        "face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite",
        "b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f",
    ),
    "hand": (
        "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
    ),
}


def model_bytes(part):
    resource, expected = MODELS[part]
    path = Path("models") / Path(resource).name
    if path.exists():
        data = path.read_bytes()
    else:
        url = "https://storage.googleapis.com/mediapipe-models/" + resource
        with urlopen(url, timeout=30) as response:
            data = response.read(10_000_000)
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Invalid model. Remove {path} if present and retry.")
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            tmp.write(data)
        Path(tmp.name).replace(path)
    return data


def hand_box(points, width, height):
    xs = [p.x * width for p in points]
    ys = [p.y * height for p in points]
    pad = max(max(xs) - min(xs), max(ys) - min(ys)) * 0.1
    return (min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad)


def tiles(width, height, part):
    # Square crops keep details large in the detectors' fixed-size inputs.
    side = min(width, height)
    sizes = [side]
    if part == "face" and side >= 400:
        sizes.append(round(side * 0.4))
    for size in sizes:
        def offsets(length):
            count = min(9, math.ceil((length - size) / (0.65 * size)) + 1)
            return np.linspace(0, length - size, count, dtype=int)

        for x in offsets(width):
            for y in offsets(height):
                yield int(x), int(y), size


def detect_parts(part, image):
    import mediapipe as mp
    from mediapipe.tasks.python import vision

    height, width = image.shape[:2]
    base = mp.tasks.BaseOptions(model_asset_buffer=model_bytes(part))
    if part == "face":
        options = vision.FaceDetectorOptions(base_options=base, min_detection_confidence=0.7)
        detector = vision.FaceDetector.create_from_options(options)
    else:
        options = vision.HandLandmarkerOptions(base_options=base, num_hands=10)
        detector = vision.HandLandmarker.create_from_options(options)

    boxes, scores = [], []
    with detector:
        for x, y, size in tiles(width, height, part):
            crop = image[y:y + size, x:x + size]
            frame = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            result = detector.detect(frame)
            if part == "face":
                for face in result.detections:
                    b = face.bounding_box
                    boxes.append((x + b.origin_x, y + b.origin_y, b.width, b.height))
                    scores.append(face.categories[0].score)
            else:
                for points in result.hand_landmarks:
                    x1, y1, x2, y2 = hand_box(points, size, size)
                    boxes.append((x + x1, y + y1, x2 - x1, y2 - y1))
                    # Prefer the fuller view. Handedness is not a detection confidence.
                    scores.append((x2 - x1) * (y2 - y1))

    results = []
    for i in cv2.dnn.NMSBoxes(boxes, scores, 0.0, 0.3):
        x, y, w, h = boxes[i]
        rect = (max(0, int(x)), max(0, int(y)),
                min(width - 1, int(x + w)), min(height - 1, int(y + h)))
        if rect[0] < rect[2] and rect[1] < rect[3]:
            results.append((part, scores[i] if part == "face" else None, rect))
    return results
