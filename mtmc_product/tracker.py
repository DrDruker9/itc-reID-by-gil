"""
BoT-SORT tracker via ultralytics.
Uses YOLOv8 model.track() which integrates detection + BoT-SORT in one call.
BoT-SORT = Kalman filter + camera motion compensation + appearance Re-ID.

Wraps the ultralytics output into our Track dataclass for the rest of the pipeline.
"""
from dataclasses import dataclass
import numpy as np

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None


@dataclass
class Track:
    """A tracked vehicle within a single camera."""
    track_id: int
    bbox: np.ndarray                          # current [x1, y1, x2, y2]
    confidence: float = 0.0
    class_id: int = 2                         # COCO class
    first_seen_frame: int = 0
    last_seen_frame: int = 0
    first_seen_time: float = 0.0              # seconds from video start
    last_seen_time: float = 0.0
    hits: int = 1                             # total matched detections
    active: bool = True
    best_crop: np.ndarray | None = None       # BGR crop with highest confidence
    best_crop_conf: float = 0.0
    feature: np.ndarray | None = None         # CLIP-SENet embedding (set externally)
    display_id: int | None = None             # when set (after cross-cam match), show this ID instead of track_id


def _crop_from_frame(frame: np.ndarray, bbox: np.ndarray) -> np.ndarray:
    """Extract a BGR crop from a frame given [x1,y1,x2,y2]."""
    h, w = frame.shape[:2]
    x1 = max(0, int(bbox[0]))
    y1 = max(0, int(bbox[1]))
    x2 = min(w, int(bbox[2]))
    y2 = min(h, int(bbox[3]))
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return np.zeros((1, 1, 3), dtype=np.uint8)
    return crop.copy()


class BoTSORTTracker:
    """
    Unified detection + tracking using ultralytics BoT-SORT.

    Internally calls model.track() which runs:
      1. YOLOv8 detection
      2. BoT-SORT association (Kalman + CMC + appearance)
      3. Returns tracked objects with persistent IDs

    Manages track lifecycle: when a track disappears for max_age frames,
    it is marked as "departed" and emitted to the pipeline for cross-camera matching.
    """

    DEFAULT_VEHICLE_CLASSES = {2, 5, 7}  # car, bus, truck

    def __init__(
        self,
        model_name: str = "yolov8m.pt",
        confidence_threshold: float = 0.5,
        vehicle_classes: list[int] | None = None,
        tracker_type: str = "botsort",
        max_age: int = 30,
        min_hits: int = 3,
        imgsz: int = 640,
    ):
        if YOLO is None:
            raise ImportError("ultralytics is required: pip install ultralytics")
        self.model = YOLO(model_name)
        self.conf_thresh = confidence_threshold
        self.vehicle_classes = set(vehicle_classes) if vehicle_classes else self.DEFAULT_VEHICLE_CLASSES
        self.tracker_type = tracker_type  # "botsort" or "bytetrack"
        self.max_age = max_age
        self.min_hits = min_hits
        self.imgsz = imgsz

        # Internal state: track_id -> Track
        self._tracks: dict[int, Track] = {}
        # How many consecutive frames each track has been missing
        self._missing_count: dict[int, int] = {}
        self.departed_tracks: list[Track] = []

    def update(
        self,
        frame: np.ndarray,
        frame_idx: int,
        timestamp: float,
    ) -> tuple[list[Track], list[Track]]:
        """
        Run detection + BoT-SORT tracking on a single frame.
        Returns (confirmed_active_tracks, newly_departed_tracks).
        """
        # Run YOLOv8 + BoT-SORT in one call
        results = self.model.track(
            frame,
            conf=self.conf_thresh,
            classes=list(self.vehicle_classes),
            tracker=f"{self.tracker_type}.yaml",
            imgsz=self.imgsz,
            persist=True,
            verbose=False,
        )

        # Collect tracked IDs seen this frame
        seen_ids = set()

        for r in results:
            boxes = r.boxes
            if boxes is None or boxes.id is None:
                continue

            for i in range(len(boxes)):
                track_id = int(boxes.id[i].item())
                cls_id = int(boxes.cls[i].item())
                conf = float(boxes.conf[i].item())
                xyxy = boxes.xyxy[i].cpu().numpy().astype(int)

                seen_ids.add(track_id)

                if track_id in self._tracks:
                    # Update existing track
                    trk = self._tracks[track_id]
                    trk.bbox = xyxy
                    trk.confidence = conf
                    trk.class_id = cls_id
                    trk.last_seen_frame = frame_idx
                    trk.last_seen_time = timestamp
                    trk.hits += 1
                    self._missing_count[track_id] = 0

                    # Update best crop if higher confidence
                    if conf > trk.best_crop_conf:
                        trk.best_crop = _crop_from_frame(frame, xyxy)
                        trk.best_crop_conf = conf
                else:
                    # New track
                    trk = Track(
                        track_id=track_id,
                        bbox=xyxy,
                        confidence=conf,
                        class_id=cls_id,
                        first_seen_frame=frame_idx,
                        last_seen_frame=frame_idx,
                        first_seen_time=timestamp,
                        last_seen_time=timestamp,
                        best_crop=_crop_from_frame(frame, xyxy),
                        best_crop_conf=conf,
                    )
                    self._tracks[track_id] = trk
                    self._missing_count[track_id] = 0

        # Check for departed tracks (not seen this frame)
        newly_departed = []
        to_remove = []
        for tid, trk in self._tracks.items():
            if tid not in seen_ids:
                self._missing_count[tid] = self._missing_count.get(tid, 0) + 1
                if self._missing_count[tid] > self.max_age:
                    trk.active = False
                    if trk.hits >= self.min_hits:
                        self.departed_tracks.append(trk)
                        newly_departed.append(trk)
                    to_remove.append(tid)

        for tid in to_remove:
            del self._tracks[tid]
            del self._missing_count[tid]

        # Confirmed active tracks (enough hits)
        confirmed = [t for t in self._tracks.values()
                     if t.hits >= self.min_hits and t.active]

        return confirmed, newly_departed
