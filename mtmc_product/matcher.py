"""
Cross-camera vehicle matcher.
Combines appearance similarity (cosine) with travel-time plausibility (Gaussian).

Confidence = S_app * (time_floor + (1 - time_floor) * S_time)
  S_app  = cosine_similarity(feat_a, feat_b)   in [0, 1]
  S_time = exp(-(dt - mu)^2 / (2 * sigma^2))   in (0, 1]
  time_floor = 0.7  →  temporal score can only reduce confidence by up to 30%

Appearance drives the match; time is a mild bonus / penalty.
"""
from dataclasses import dataclass
import math
import time
import numpy as np
from .tracker import Track


@dataclass
class Match:
    """A confirmed cross-camera vehicle match."""
    cam1_track_id: int
    cam2_track_id: int
    appearance_score: float
    temporal_score: float
    confidence: float
    travel_time: float         # seconds
    cam1_crop: np.ndarray | None = None   # BGR
    cam2_crop: np.ndarray | None = None   # BGR
    timestamp: float = 0.0     # wall-clock time of match


class CrossCameraMatcher:
    """
    Maintains a gallery of departed tracks from camera 1.
    When a new track is confirmed on camera 2, queries the gallery
    using appearance + temporal scoring.
    """

    def __init__(
        self,
        expected_travel_time: float = 120.0,
        travel_tolerance: float = 45.0,
        confidence_threshold: float = 0.5,
        max_gallery_age: float = 300.0,
        time_floor: float = 0.7,
    ):
        self.mu = expected_travel_time
        self.sigma = travel_tolerance
        self.conf_thresh = confidence_threshold
        self.max_gallery_age = max_gallery_age
        self.time_floor = time_floor  # min weight of temporal component

        # Gallery: list of (track, feature, departure_time)
        self.gallery: list[tuple[Track, np.ndarray, float]] = []

    def add_to_gallery(self, track: Track, feature: np.ndarray) -> None:
        """Add a departed camera-1 track to the gallery."""
        self.gallery.append((track, feature, track.last_seen_time))

    def _temporal_score(self, travel_time: float) -> float:
        """Gaussian plausibility score for a given travel time."""
        if self.sigma <= 0:
            return 1.0
        return math.exp(-((travel_time - self.mu) ** 2) / (2 * self.sigma ** 2))

    def _appearance_score(self, feat_a: np.ndarray, feat_b: np.ndarray) -> float:
        """Cosine similarity in [0, 1]."""
        # Features are already L2-normalised, so dot product = cosine sim
        sim = float(np.dot(feat_a, feat_b))
        return max(0.0, sim)  # clamp negatives to 0

    def query(self, track: Track, feature: np.ndarray) -> Match | None:
        """
        Try to match a camera-2 track against the gallery.
        Returns the best Match above threshold, or None.
        """
        if len(self.gallery) == 0:
            return None

        best_match = None
        best_conf = 0.0
        best_idx = -1

        query_time = track.first_seen_time

        for i, (g_track, g_feat, g_depart_time) in enumerate(self.gallery):
            travel_time = query_time - g_depart_time

            # Skip if travel time is negative (cam2 track appeared before cam1 departed)
            if travel_time < 0:
                continue

            s_app = self._appearance_score(g_feat, feature)
            s_time = self._temporal_score(travel_time)
            # Appearance-first: time can only reduce score by (1 - time_floor)
            # e.g. time_floor=0.7 → worst-case temporal penalty is 30%
            confidence = s_app * (self.time_floor + (1.0 - self.time_floor) * s_time)

            if confidence > best_conf:
                best_conf = confidence
                best_idx = i
                best_match = Match(
                    cam1_track_id=g_track.track_id,
                    cam2_track_id=track.track_id,
                    appearance_score=s_app,
                    temporal_score=s_time,
                    confidence=confidence,
                    travel_time=travel_time,
                    cam1_crop=g_track.best_crop,
                    cam2_crop=track.best_crop,
                    timestamp=time.time(),
                )

        if best_match is not None and best_conf >= self.conf_thresh:
            # Remove matched entry from gallery
            self.gallery.pop(best_idx)
            return best_match

        return None

    def prune_gallery(self, current_time: float) -> int:
        """Remove stale gallery entries. Returns number removed."""
        before = len(self.gallery)
        self.gallery = [
            (t, f, dt) for t, f, dt in self.gallery
            if (current_time - dt) < self.max_gallery_age
        ]
        return before - len(self.gallery)
