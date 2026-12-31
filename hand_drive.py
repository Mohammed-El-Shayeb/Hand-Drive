"""
Hand Drive - control PC games with hand gestures through a webcam.

    Open hand            -> W  (drive forward)
    Open hand, left side -> W + A  (steer left)
    Open hand, right side-> W + D  (steer right)
    Closed fist          -> S  (brake / reverse)
    No hand in view      -> all keys released

Created by Mohammed El-Shayeb - https://mohammed-el-shayeb.com
"""

import argparse
import math
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

MODEL_URL = (    # official link from the MediaPipe Hand Landmarker guide
    "https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full/"
    "resolve/main/hand_landmarker.task"
)
MODEL_PATH = Path(__file__).with_name("hand_landmarker.task")

# Landmark indexes of the MediaPipe hand model
WRIST = 0
PALM = (0, 5, 17)                                   # wrist, index base, pinky base
FINGERS = ((8, 6), (12, 10), (16, 14), (20, 18))    # (tip, middle joint)
CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)

# Steering zones, as a fraction of the frame width
LEFT_ZONE = 0.40
RIGHT_ZONE = 0.60

GOLD, RED, DARK = (30, 176, 242), (31, 43, 214), (14, 26, 32)   # BGR


def count_extended_fingers(landmarks, aspect=1.0):
    """Count open fingers (thumb excluded), whichever way the hand is rotated.

    A finger is open when its tip is farther from the wrist than its middle joint.
    """
    wrist = landmarks[WRIST]

    def distance(index):
        point = landmarks[index]
        return math.hypot((point.x - wrist.x) * aspect, point.y - wrist.y)

    return sum(distance(tip) > distance(joint) * 1.1 for tip, joint in FINGERS)


def read_gesture(landmarks, aspect=1.0):
    """Return 'open', 'fist' or None when the hand is somewhere in between."""
    extended = count_extended_fingers(landmarks, aspect)
    if extended >= 3:
        return "open"
    if extended <= 1:
        return "fist"
    return None


def read_steering(landmarks):
    """Return 'left', 'right' or 'straight' from the palm position in the frame."""
    x = sum(landmarks[i].x for i in PALM) / len(PALM)
    if x < LEFT_ZONE:
        return "left"
    if x > RIGHT_ZONE:
        return "right"
    return "straight"


def keys_for(landmarks, aspect=1.0):
    """Translate one detected hand into the set of keys that should be held."""
    gesture = read_gesture(landmarks, aspect)
    if gesture == "fist":
        return {"s"}
    if gesture == "open":
        return {"w"} | {"left": {"a"}, "right": {"d"}}.get(read_steering(landmarks), set())
    return set()


class KeyHolder:
    """Holds keys down like a real player and releases only what changed."""

    def __init__(self, keyboard=None):
        self.keyboard = keyboard      # None = preview only, no key is pressed
        self.held = set()

    def update(self, wanted):
        for key in self.held - wanted:
            if self.keyboard:
                self.keyboard.release(key)
        for key in wanted - self.held:
            if self.keyboard:
                self.keyboard.press(key)
        self.held = set(wanted)

    def release_all(self):
        self.update(set())


def ensure_model():
    """Download the MediaPipe hand model once, next to this file."""
    if MODEL_PATH.exists():
        return
    print("Downloading the hand tracking model (first run only)...")
    partial = MODEL_PATH.with_suffix(".part")
    urllib.request.urlretrieve(MODEL_URL, partial)
    partial.replace(MODEL_PATH)


def draw(frame, landmarks, keys):
    height, width = frame.shape[:2]
    for zone in (LEFT_ZONE, RIGHT_ZONE):
        cv2.line(frame, (int(zone * width), 0), (int(zone * width), height), GOLD, 1)
    if landmarks:
        points = [(int(p.x * width), int(p.y * height)) for p in landmarks]
        for start, end in CONNECTIONS:
            cv2.line(frame, points[start], points[end], GOLD, 2)
        for point in points:
            cv2.circle(frame, point, 5, RED, -1)
    label = " + ".join(k.upper() for k in "wasd" if k in keys) or "-"
    cv2.rectangle(frame, (10, 10), (190, 60), DARK, -1)
    cv2.putText(frame, label, (24, 46), cv2.FONT_HERSHEY_SIMPLEX, 1, GOLD, 2)


def parse_args():
    parser = argparse.ArgumentParser(description="Control PC games with hand gestures.")
    parser.add_argument("--camera", type=int, default=0, help="camera index (default: 0)")
    parser.add_argument("--preview", action="store_true",
                        help="show the detected keys without pressing them")
    return parser.parse_args()


def main():
    args = parse_args()
    ensure_model()

    keyboard = None
    if not args.preview:
        from pynput.keyboard import Controller
        keyboard = Controller()
    keys = KeyHolder(keyboard)

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.7,
        min_tracking_confidence=0.7,
    )

    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        raise SystemExit(f"Could not open camera {args.camera}.")

    print("Hand Drive is running. Press Q or Esc in the camera window to quit.")
    last_ms, failed_reads = -1, 0
    try:
        with vision.HandLandmarker.create_from_options(options) as detector:
            while True:
                ok, frame = camera.read()
                if not ok:
                    keys.release_all()
                    failed_reads += 1
                    if failed_reads > 50:
                        raise SystemExit("The camera stopped sending images.")
                    time.sleep(0.02)
                    continue
                failed_reads = 0

                frame = cv2.flip(frame, 1)      # mirror, so left is your left
                height, width = frame.shape[:2]
                image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                 data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                last_ms = max(last_ms + 1, int(time.monotonic() * 1000))
                hands = detector.detect_for_video(image, last_ms).hand_landmarks

                landmarks = hands[0] if hands else None
                keys.update(keys_for(landmarks, width / height) if landmarks else set())

                draw(frame, landmarks, keys.held)
                cv2.imshow("Hand Drive", frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
    finally:
        keys.release_all()      # never leave a key stuck down
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
