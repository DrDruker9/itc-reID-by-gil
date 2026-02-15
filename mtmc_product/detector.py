"""
Vehicle detection using YOLOv8.
Filters to vehicle classes (car, bus, truck) and returns bounding boxes.
"""
from dataclasses import dataclass
import numpy as np

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None


@dataclass
class Detection:
    """A single vehicle detection in a frame."""
    bbox: np.ndarray       # [x1, y1, x2, y2] in pixels
    confidence: float
    class_id: int
    frame_idx: int


class VehicleDetector:
    """YOLOv8 wrapper that detects vehicles only."""

    # COCO class IDs for vehicles
    DEFAULT_VEHICLE_CLASSES = {2, 5, 7}  # car, bus, truck

    def __init__(
        self,
        model_name: str = "yolov8m.pt",
        confidence_threshold: float = 0.5,
        vehicle_classes: list[int] | None = None,
    ):
        if YOLO is None:
            raise ImportError("ultralytics is required: pip install ultralytics")
        self.model = YOLO(model_name)
        self.conf_thresh = confidence_threshold
        self.vehicle_classes = set(vehicle_classes) if vehicle_classes else self.DEFAULT_VEHICLE_CLASSES

    def detect(self, frame: np.ndarray, frame_idx: int = 0) -> list[Detection]:
        """
        Run detection on a single BGR frame.
        Returns list of Detection for vehicles only.
        """
        results = self.model(frame, conf=self.conf_thresh, verbose=False)
        detections = []
        for r in results:
            boxes = r.boxes
            if boxes is None:
                continue
            for i in range(len(boxes)):
                cls_id = int(boxes.cls[i].item())
                if cls_id not in self.vehicle_classes:
                    continue
                conf = float(boxes.conf[i].item())
                xyxy = boxes.xyxy[i].cpu().numpy().astype(int)
                detections.append(Detection(
                    bbox=xyxy,
                    confidence=conf,
                    class_id=cls_id,
                    frame_idx=frame_idx,
                ))
        return detections
