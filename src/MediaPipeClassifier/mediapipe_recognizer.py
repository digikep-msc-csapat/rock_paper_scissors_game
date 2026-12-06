import os
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

GESTURE_NAMES = {
    "rock": "KŐ",
    "paper": "PAPÍR",
    "scissors": "OLLÓ",
}


class MediaPipeRecognizer:
    def __init__(self, model_path: str = None):
        if model_path is None:
            base_dir = os.path.dirname(os.path.abspath(__file__))
            model_path = os.path.join(base_dir, "hand_landmarker.task")
            if not os.path.exists(model_path):
                model_path = "hand_landmarker.task"

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")

        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.detector = vision.HandLandmarker.create_from_options(options)

    def close(self):
        if self.detector is not None:
            self.detector.close()
            self.detector = None

    @staticmethod
    def classify_landmarks(landmarks):
        points = landmarks

        def dist(a, b):
            return ((a.x - b.x) ** 2 + (a.y - b.y) ** 2) ** 0.5

        wrist = points[0]

        finger_pairs = [
            (8, 6),   # index
            (12, 10), # middle
            (16, 14), # ring
            (20, 18), # pinky
        ]

        extended = []
        for tip_idx, pip_idx in finger_pairs:
            tip_dist = dist(points[tip_idx], wrist)
            pip_dist = dist(points[pip_idx], wrist)
            extended.append(tip_dist > pip_dist * 1.15)

        thumb_tip = points[4]
        thumb_ip = points[3]
        thumb_extended = dist(thumb_tip, wrist) > dist(thumb_ip, wrist) * 1.1

        count = sum(extended) + (1 if thumb_extended else 0)

        if count <= 1:
            return "rock", None
        if extended[0] and extended[1] and not extended[2] and not extended[3]:
            return "scissors", None
        if count >= 4:
            return "paper", None

        return None, None

    def detect(self, frame):
        if self.detector is None:
            return []

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.detector.detect(mp_image)

        detected = []

        if not result.hand_landmarks:
            return detected

        height, width = frame.shape[:2]

        for hand_landmarks in result.hand_landmarks:
            xs = [p.x for p in hand_landmarks]
            ys = [p.y for p in hand_landmarks]
            x1 = max(0, int(min(xs) * width) - 25)
            y1 = max(0, int(min(ys) * height) - 25)
            x2 = min(width, int(max(xs) * width) + 25)
            y2 = min(height, int(max(ys) * height) + 25)

            if x2 - x1 < 20 or y2 - y1 < 20:
                continue

            label, confidence = self.classify_landmarks(hand_landmarks)

            cv2.rectangle(frame, (x1, y1), (x2, y2), (190, 110, 255), 2)

            for p in hand_landmarks:
                cx, cy = int(p.x * width), int(p.y * height)
                cv2.circle(frame, (cx, cy), 4, (0, 255, 0), -1)

            connections = [
                (0, 1), (1, 2), (2, 3), (3, 4),
                (0, 5), (5, 6), (6, 7), (7, 8),
                (0, 9), (9, 10), (10, 11), (11, 12),
                (0, 13), (13, 14), (14, 15), (15, 16),
                (0, 17), (17, 18), (18, 19), (19, 20),
                (5, 9), (9, 13), (13, 17),
            ]
            for s, e in connections:
                x1c = int(hand_landmarks[s].x * width)
                y1c = int(hand_landmarks[s].y * height)
                x2c = int(hand_landmarks[e].x * width)
                y2c = int(hand_landmarks[e].y * height)
                cv2.line(frame, (x1c, y1c), (x2c, y2c), (255, 100, 50), 2)

            center_x = (x1 + x2) // 2
            detected.append((center_x, label, confidence))

            if label:
                hu_label = GESTURE_NAMES.get(label, label.upper())
                shown = f"{hu_label}"
            else:
                shown = "..."

            cv2.putText(
                frame, shown, (x1, max(25, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (255, 190, 80), 2
            )

        detected.sort(key=lambda item: item[0])
        return detected[:2]

    def detect_boxes(self, frame):
        if self.detector is None:
            return []

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.detector.detect(mp_image)

        boxes = []
        if not result.hand_landmarks:
            return boxes

        height, width = frame.shape[:2]

        for hand_landmarks in result.hand_landmarks:
            xs = [p.x for p in hand_landmarks]
            ys = [p.y for p in hand_landmarks]
            x1 = max(0, int(min(xs) * width) - 25)
            y1 = max(0, int(min(ys) * height) - 25)
            x2 = min(width, int(max(xs) * width) + 25)
            y2 = min(height, int(max(ys) * height) + 25)

            if x2 - x1 < 20 or y2 - y1 < 20:
                continue

            center_x = (x1 + x2) // 2
            boxes.append((x1, y1, x2, y2, center_x))

        boxes.sort(key=lambda b: b[4])
        return boxes[:2]
    