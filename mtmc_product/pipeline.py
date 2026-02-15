"""
Pipeline orchestrator: processes two video files in a synchronised loop,
running detection+tracking (BoT-SORT) -> feature extraction -> cross-camera matching.
Emits events that the web layer consumes.
Saves match crops to disk and writes a running results JSON.
"""
import base64
import json
import os
import time
import threading
import queue
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np

from .tracker import BoTSORTTracker, Track
from .feature_extractor import FeatureExtractor
from .matcher import CrossCameraMatcher, Match


# Output directory for crops and results
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "results", "mtmc_matches")


def _encode_crop_b64(crop_bgr: np.ndarray, max_side: int = 128) -> str:
    """Resize crop and encode as base64 JPEG for web transport."""
    if crop_bgr is None or crop_bgr.size == 0:
        return ""
    h, w = crop_bgr.shape[:2]
    if max(h, w) > max_side:
        scale = max_side / max(h, w)
        crop_bgr = cv2.resize(crop_bgr, (int(w * scale), int(h * scale)))
    _, buf = cv2.imencode(".jpg", crop_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _save_crop(crop_bgr: np.ndarray, path: str):
    """Save a BGR crop to disk."""
    if crop_bgr is not None and crop_bgr.size > 0:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        cv2.imwrite(path, crop_bgr)


class CameraPipeline:
    """Processes a single video: detection + BoT-SORT tracking per frame."""

    def __init__(
        self,
        name: str,
        video_path: str,
        tracker: BoTSORTTracker,
        process_every_n: int = 1,
    ):
        self.name = name
        self.video_path = video_path
        self.tracker = tracker
        self.process_every_n = max(1, process_every_n)
        self.cap: cv2.VideoCapture | None = None
        self.fps: float = 30.0
        self.frame_idx: int = 0
        self.finished: bool = False

    def open(self) -> bool:
        self.cap = cv2.VideoCapture(self.video_path)
        if not self.cap.isOpened():
            print(f"[{self.name}] ERROR: cannot open {self.video_path}")
            return False
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        skip_info = f" (processing every {self.process_every_n} frames)" if self.process_every_n > 1 else ""
        print(f"[{self.name}] Opened {self.video_path}: {total} frames @ {self.fps:.1f} fps{skip_info}")
        return True

    def read_frame(self) -> tuple[np.ndarray | None, float]:
        """Read next frame, skipping intermediate frames via grab() for speed.
        Returns (frame_bgr, timestamp_seconds) or (None, 0)."""
        if self.cap is None or self.finished:
            return None, 0.0
        # Skip N-1 frames using grab() (fast, no decode)
        for _ in range(self.process_every_n - 1):
            if not self.cap.grab():
                self.finished = True
                return None, 0.0
            self.frame_idx += 1
        # Decode the Nth frame
        ret, frame = self.cap.read()
        if not ret:
            self.finished = True
            return None, 0.0
        timestamp = self.frame_idx / self.fps
        self.frame_idx += 1
        return frame, timestamp

    def process_frame(self, frame: np.ndarray, timestamp: float):
        """Run BoT-SORT detection + tracking on a single frame."""
        confirmed, departed = self.tracker.update(frame, self.frame_idx, timestamp)
        return confirmed, departed

    def release(self):
        if self.cap:
            self.cap.release()


def _draw_tracks(frame: np.ndarray, tracks: list[Track], color=(0, 255, 0)) -> np.ndarray:
    """Draw bounding boxes and track IDs on frame. Uses display_id when set (same ID as first camera after match)."""
    annotated = frame.copy()
    for trk in tracks:
        x1, y1, x2, y2 = trk.bbox
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        id_label = trk.display_id if trk.display_id is not None else trk.track_id
        label = f"ID {id_label}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(annotated, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
        cv2.putText(annotated, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    return annotated


class MTMCPipeline:
    """
    Main pipeline: runs both cameras, extracts features for departed/new tracks,
    performs cross-camera matching, and pushes events to a queue for the web layer.
    Saves crops and results JSON to disk.
    """

    def __init__(self, cfg: dict, event_queue: queue.Queue):
        self.cfg = cfg
        self.event_queue = event_queue
        self.running = False
        self._thread: threading.Thread | None = None

        # Output directory
        self.output_dir = OUTPUT_DIR
        os.makedirs(self.output_dir, exist_ok=True)
        self.results_json_path = os.path.join(self.output_dir, "matches.json")

        # Project root for resolving relative paths in config
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

        # Shared config
        det_cfg = cfg["detection"]
        trk_cfg = cfg["tracking"]
        cam_cfg = cfg["cameras"]

        # Re-ID feature extractor (resolve relative checkpoint path)
        reid_cfg = cfg["reid"]
        ckpt_path = reid_cfg["checkpoint"]
        if not os.path.isabs(ckpt_path):
            ckpt_path = os.path.join(project_root, ckpt_path)
        self.feature_extractor = FeatureExtractor(
            checkpoint_path=ckpt_path,
            image_size=reid_cfg.get("image_size", 224),
            device=reid_cfg.get("device", "auto"),
            half=reid_cfg.get("half", False),
        )

        # Cross-camera matcher
        tt_cfg = cfg["travel_time"]
        match_cfg = cfg["matching"]
        self.matcher = CrossCameraMatcher(
            expected_travel_time=tt_cfg["expected_seconds"],
            travel_tolerance=tt_cfg["tolerance_seconds"],
            confidence_threshold=match_cfg["confidence_threshold"],
            max_gallery_age=match_cfg.get("max_gallery_age", 300),
            time_floor=match_cfg.get("time_floor", 0.7),
        )

        # Pipeline-level settings
        pipe_cfg = cfg.get("pipeline", {})
        process_every_n = pipe_cfg.get("process_every_n", 1)

        # Per-camera pipelines (resolve relative video paths)
        v1 = cam_cfg["cam1"]["video_path"]
        v2 = cam_cfg["cam2"]["video_path"]
        if not os.path.isabs(v1):
            v1 = os.path.join(project_root, v1)
        if not os.path.isabs(v2):
            v2 = os.path.join(project_root, v2)
        self.cam1 = CameraPipeline(
            name=cam_cfg["cam1"]["name"],
            video_path=v1,
            tracker=BoTSORTTracker(
                model_name=det_cfg["model"],
                confidence_threshold=det_cfg["confidence_threshold"],
                vehicle_classes=det_cfg.get("vehicle_classes"),
                tracker_type=trk_cfg.get("tracker_type", "botsort"),
                max_age=trk_cfg["max_age"],
                min_hits=trk_cfg["min_hits"],
                imgsz=det_cfg.get("imgsz", 640),
            ),
            process_every_n=process_every_n,
        )
        self.cam2 = CameraPipeline(
            name=cam_cfg["cam2"]["name"],
            video_path=v2,
            tracker=BoTSORTTracker(
                model_name=det_cfg["model"],
                confidence_threshold=det_cfg["confidence_threshold"],
                vehicle_classes=det_cfg.get("vehicle_classes"),
                tracker_type=trk_cfg.get("tracker_type", "botsort"),
                max_age=trk_cfg["max_age"],
                min_hits=trk_cfg["min_hits"],
                imgsz=det_cfg.get("imgsz", 640),
            ),
            process_every_n=process_every_n,
        )

        self.matches: list[Match] = []
        self._match_records: list[dict] = []  # for JSON export

    def _emit(self, event_type: str, data: dict):
        """Push an event to the queue (non-blocking)."""
        try:
            self.event_queue.put_nowait({"type": event_type, **data})
        except queue.Full:
            pass

    def _save_match(self, match: Match, match_idx: int) -> dict:
        """Save crops to disk and return a record dict for JSON."""
        cam1_crop_path = os.path.join(self.output_dir,
                                       f"match_{match_idx:04d}_cam1_track{match.cam1_track_id}.jpg")
        cam2_crop_path = os.path.join(self.output_dir,
                                       f"match_{match_idx:04d}_cam2_track{match.cam2_track_id}.jpg")

        _save_crop(match.cam1_crop, cam1_crop_path)
        _save_crop(match.cam2_crop, cam2_crop_path)

        record = {
            "match_id": match_idx,
            "cam1_track_id": match.cam1_track_id,
            "cam2_track_id": match.cam2_track_id,
            "appearance_score": round(match.appearance_score, 4),
            "temporal_score": round(match.temporal_score, 4),
            "confidence": round(match.confidence, 4),
            "travel_time_seconds": round(match.travel_time, 2),
            "cam1_crop": os.path.basename(cam1_crop_path),
            "cam2_crop": os.path.basename(cam2_crop_path),
        }
        return record

    def _write_results_json(self):
        """Write accumulated match records to JSON."""
        output = {
            "total_matches": len(self._match_records),
            "config": {
                "cam1": self.cfg["cameras"]["cam1"]["name"],
                "cam2": self.cfg["cameras"]["cam2"]["name"],
                "expected_travel_time": self.cfg["travel_time"]["expected_seconds"],
                "tolerance": self.cfg["travel_time"]["tolerance_seconds"],
                "confidence_threshold": self.cfg["matching"]["confidence_threshold"],
            },
            "matches": self._match_records,
        }
        with open(self.results_json_path, "w") as f:
            json.dump(output, f, indent=2)

    def start(self):
        """Start pipeline in a background thread."""
        self.running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self.running = False
        if self._thread:
            self._thread.join(timeout=5)

    @staticmethod
    def _read_and_track(cam: CameraPipeline):
        """Read a frame and run detection+tracking. Thread-safe per camera."""
        frame, ts = cam.read_frame()
        confirmed, departed = [], []
        if frame is not None:
            confirmed, departed = cam.process_frame(frame, ts)
        return frame, ts, confirmed, departed

    def _run(self):
        """Main processing loop with parallel camera processing and batch ReID."""
        if not self.cam1.open() or not self.cam2.open():
            self._emit("error", {"message": "Failed to open video files"})
            return

        web_fps = self.cfg.get("web", {}).get("fps", 10)
        frame_interval = 1.0 / web_fps
        last_emit_time = 0.0
        min_hits = self.cfg["tracking"]["min_hits"]

        print(f"[Pipeline] Starting processing loop (parallel cameras, batch ReID) ...")
        print(f"[Pipeline] Crops & JSON will be saved to: {self.output_dir}")

        # Thread pool for parallel camera processing
        with ThreadPoolExecutor(max_workers=2) as pool:
            while self.running and not (self.cam1.finished and self.cam2.finished):
                # --- Process both cameras in parallel ---
                future1 = pool.submit(self._read_and_track, self.cam1)
                future2 = pool.submit(self._read_and_track, self.cam2)

                frame1, ts1, confirmed1, departed1 = future1.result()
                frame2, ts2, confirmed2, departed2 = future2.result()

                # --- Batch ReID for cam1 departed tracks ---
                annotated1 = None
                if frame1 is not None:
                    annotated1 = _draw_tracks(frame1, confirmed1, color=(0, 255, 0))

                    dep_crops = []
                    dep_tracks = []
                    for trk in departed1:
                        if trk.best_crop is not None and trk.best_crop.size > 0:
                            dep_crops.append(trk.best_crop)
                            dep_tracks.append(trk)
                    if dep_crops:
                        feats = self.feature_extractor.extract_batch(dep_crops)
                        for trk, feat in zip(dep_tracks, feats):
                            trk.feature = feat
                            self.matcher.add_to_gallery(trk, feat)

                # --- Batch ReID for cam2 newly-confirmed tracks ---
                annotated2 = None
                if frame2 is not None:
                    annotated2 = _draw_tracks(frame2, confirmed2, color=(255, 200, 0))

                    conf_crops = []
                    conf_tracks = []
                    for trk in confirmed2:
                        if trk.hits == min_hits and trk.best_crop is not None:
                            conf_crops.append(trk.best_crop)
                            conf_tracks.append(trk)
                    if conf_crops:
                        feats = self.feature_extractor.extract_batch(conf_crops)
                        for trk, feat in zip(conf_tracks, feats):
                            trk.feature = feat
                            match = self.matcher.query(trk, feat)
                            if match is not None:
                                trk.display_id = match.cam1_track_id
                                self.matches.append(match)
                                match_idx = len(self.matches)
                                record = self._save_match(match, match_idx)
                                self._match_records.append(record)
                                self._write_results_json()
                                cam1_b64 = _encode_crop_b64(match.cam1_crop)
                                cam2_b64 = _encode_crop_b64(match.cam2_crop)
                                self._emit("match", {
                                    "match_id": match_idx,
                                    "cam1_track_id": match.cam1_track_id,
                                    "cam2_track_id": match.cam2_track_id,
                                    "appearance_score": round(match.appearance_score, 3),
                                    "temporal_score": round(match.temporal_score, 3),
                                    "confidence": round(match.confidence, 3),
                                    "travel_time": round(match.travel_time, 1),
                                    "cam1_crop_b64": cam1_b64,
                                    "cam2_crop_b64": cam2_b64,
                                })

                # --- Emit frame updates at target FPS ---
                now = time.time()
                if now - last_emit_time >= frame_interval:
                    last_emit_time = now
                    frame_data = {
                        "cam1_frame_idx": self.cam1.frame_idx,
                        "cam2_frame_idx": self.cam2.frame_idx,
                        "cam1_tracks": len(confirmed1),
                        "cam2_tracks": len(confirmed2),
                        "gallery_size": len(self.matcher.gallery),
                        "total_matches": len(self.matches),
                    }
                    if annotated1 is not None:
                        small1 = cv2.resize(annotated1, (640, 360))
                        _, buf1 = cv2.imencode(".jpg", small1, [cv2.IMWRITE_JPEG_QUALITY, 70])
                        frame_data["cam1_jpg"] = buf1.tobytes()
                    if annotated2 is not None:
                        small2 = cv2.resize(annotated2, (640, 360))
                        _, buf2 = cv2.imencode(".jpg", small2, [cv2.IMWRITE_JPEG_QUALITY, 70])
                        frame_data["cam2_jpg"] = buf2.tobytes()

                    self._emit("frame", frame_data)

                # Prune stale gallery entries
                current_ts = max(ts1 or 0, ts2 or 0)
                self.matcher.prune_gallery(current_ts)

        # Done — final JSON write
        self._write_results_json()
        self.cam1.release()
        self.cam2.release()
        self.running = False
        self._emit("done", {
            "total_matches": len(self.matches),
            "cam1_frames": self.cam1.frame_idx,
            "cam2_frames": self.cam2.frame_idx,
        })
        print(f"[Pipeline] Finished. {len(self.matches)} matches found.")
        print(f"[Pipeline] Results saved to: {self.results_json_path}")
