from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


class CrowdDetector:
    def __init__(self, model_path="yolov8m.pt", confidence=0.15, image_size=1280):
        model_file = Path(model_path)
        if not model_file.is_file():
            raise FileNotFoundError(f"YOLO model was not found: {model_file}")

        self.model = YOLO(str(model_file))
        self.confidence = confidence
        self.image_size = image_size

    def process_frame(self, frame, draw=True):
        results = self.model(
            frame,
            verbose=False,
            conf=self.confidence,
            imgsz=self.image_size,
        )
        person_boxes = [
            box for box in results[0].boxes
            if int(box.cls[0]) == 0
        ]
        plotted_frame = results[0].plot() if draw else None
        return person_boxes, plotted_frame

    @staticmethod
    def classify(person_count, medium_threshold=20, high_threshold=30):
        if person_count <= medium_threshold:
            return "LOW"
        if person_count <= high_threshold:
            return "MEDIUM"
        return "HIGH"

    @staticmethod
    def classify_passenger_count(
        average_passenger_count, low_threshold=20, medium_threshold=30
    ):
        if average_passenger_count <= low_threshold:
            return "LOW"
        if average_passenger_count <= medium_threshold:
            return "MEDIUM"
        return "HIGH"

    @staticmethod
    def calculate_occupancy(average_passenger_count, coach_capacity):
        if average_passenger_count < 0:
            raise ValueError("Average passenger count cannot be negative.")
        if coach_capacity <= 0:
            raise ValueError("Coach capacity must be greater than zero.")
        return average_passenger_count / coach_capacity * 100

    @staticmethod
    def classify_occupancy(occupancy_percent, low_threshold=50, medium_threshold=80):
        if occupancy_percent <= low_threshold:
            return "LOW"
        if occupancy_percent <= medium_threshold:
            return "MEDIUM"
        return "HIGH"

    @staticmethod
    def level_style(level):
        return {
            "LOW": ("#137333", "#e6f4ea", "LOW"),
            "MEDIUM": ("#b26a00", "#fff4e5", "MEDIUM"),
            "HIGH": ("#b42318", "#fef3f2", "HIGH"),
        }[level]

    @staticmethod
    def build_heatmap(frame, person_boxes):
        density = np.zeros(frame.shape[:2], dtype=np.float32)
        for box in person_boxes:
            x1, y1, x2, y2 = (
                int(value) for value in box.xyxy[0].tolist()
            )
            center = ((x1 + x2) // 2, (y1 + y2) // 2)
            cv2.circle(density, center, radius=18, color=1.0, thickness=-1)

        density = cv2.GaussianBlur(density, (0, 0), sigmaX=25)
        if density.max() == 0:
            normalized = np.zeros_like(density, dtype=np.uint8)
        else:
            normalized = cv2.normalize(
                density, None, 0, 255, cv2.NORM_MINMAX
            ).astype(np.uint8)

        colored = cv2.applyColorMap(normalized, cv2.COLORMAP_JET)
        alpha = (normalized.astype(np.float32) / 255.0 * 0.65)[:, :, np.newaxis]
        blended = (
            frame.astype(np.float32) * (1 - alpha)
            + colored.astype(np.float32) * alpha
        ).astype(np.uint8)
        return cv2.cvtColor(blended, cv2.COLOR_BGR2RGB)
