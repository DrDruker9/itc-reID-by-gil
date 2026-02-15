#!/usr/bin/env python3
"""
Render a longer time-aligned MTMC video: two cameras side-by-side with all vehicle
track IDs drawn. Time-synced via cam_timestamp so the same moment is shown in both
views; same ID = same vehicle across cameras (re-ID).

Usage:
  python scripts/make_mtmc_video.py                    # default c001, c002
  python scripts/make_mtmc_video.py --cam-a c004 --cam-b c005   # non-overlapping pair
"""
import argparse
import os
import sys
from collections import defaultdict

import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT = os.path.join(PROJECT_ROOT, "data", "cityflow_v2", "extracted")
FPS = 10
DURATION_SEC = 30  # length of output video
TARGET_H = 340
# Colors for boxes (BGR) - cycle through for visibility
COLORS = [
    (0, 255, 0),   # green
    (255, 165, 0), # orange
    (255, 255, 0), # cyan
    (0, 255, 255), # yellow
    (255, 0, 255), # magenta
    (128, 255, 128),
    (255, 128, 128),
]
WHITE = (255, 255, 255)


def load_gt(gt_path):
    """MOT format -> dict[track_id -> {frame: (x,y,w,h)}]"""
    raw = defaultdict(dict)
    if not os.path.isfile(gt_path):
        return raw
    with open(gt_path) as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 6:
                continue
            frame_id = int(parts[0])
            track_id = int(parts[1])
            x, y, w, h = int(parts[2]), int(parts[3]), int(parts[4]), int(parts[5])
            raw[track_id][frame_id] = (x, y, w, h)
    return raw


def frame_to_objects_at_frame(raw, frame_id):
    """Return {track_id: (x,y,w,h)} for all tracks present at frame_id."""
    return {tid: bboxes[frame_id] for tid, bboxes in raw.items() if frame_id in bboxes}


def parse_bias(timestamp_dir, scene):
    """cam_timestamp/S01.txt -> {cam: bias_seconds}."""
    path = os.path.join(timestamp_dir, scene + ".txt")
    out = {}
    if not os.path.isfile(path):
        return out
    with open(path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                out[parts[0]] = float(parts[1])
    return out


def draw_mtmc_frame(frame, frame_id, id_to_bbox, target_h):
    """Draw all track IDs on frame; resize to target_h."""
    out = frame.copy()
    for i, (tid, bbox) in enumerate(id_to_bbox.items()):
        x, y, w, h = bbox
        color = COLORS[tid % len(COLORS)]
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
        label = f"ID {tid}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(out, (x, y - th - 8), (x + tw + 4, y), color, -1)
        cv2.putText(out, label, (x + 2, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    cv2.putText(out, f"Frame {frame_id}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2)
    cv2.putText(out, f"Frame {frame_id}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1)
    h, w = out.shape[:2]
    r = target_h / h
    out = cv2.resize(out, (int(w * r), target_h))
    return out


def main():
    parser = argparse.ArgumentParser(description="Render time-aligned MTMC video for two cameras")
    parser.add_argument("--cam-a", default="c001", help="First camera (default: c001)")
    parser.add_argument("--cam-b", default="c002", help="Second camera (default: c002)")
    parser.add_argument("--duration", type=int, default=30, help="Video duration in seconds (default: 30)")
    parser.add_argument("--non-overlapping", action="store_true", help="Label video as non-overlapping views")
    args = parser.parse_args()
    cam_a, cam_b = args.cam_a, args.cam_b
    duration_sec = args.duration
    out_dir = os.path.join(PROJECT_ROOT, "results", f"reid_example_{cam_a}_{cam_b}")
    split, scene = "train", "S01"
    scene_dir = os.path.join(DATA_ROOT, split, scene)
    timestamp_dir = os.path.join(DATA_ROOT, "cam_timestamp")
    gt_a_path = os.path.join(scene_dir, cam_a, "gt", "gt.txt")
    gt_b_path = os.path.join(scene_dir, cam_b, "gt", "gt.txt")
    video_a_path = os.path.join(scene_dir, cam_a, "vdo.avi")
    video_b_path = os.path.join(scene_dir, cam_b, "vdo.avi")

    for p in [gt_a_path, gt_b_path, video_a_path, video_b_path]:
        if not os.path.isfile(p):
            print(f"Missing: {p}")
            sys.exit(1)

    biases = parse_bias(timestamp_dir, scene)
    bias_a = biases.get(cam_a, 0.0)
    bias_b = biases.get(cam_b, 0.0)

    raw_a = load_gt(gt_a_path)
    raw_b = load_gt(gt_b_path)
    max_frame_a = max(f for bboxes in raw_a.values() for f in bboxes.keys()) if raw_a else 0
    max_frame_b = max(f for bboxes in raw_b.values() for f in bboxes.keys()) if raw_b else 0
    total_frames_a = int(cv2.VideoCapture(video_a_path).get(cv2.CAP_PROP_FRAME_COUNT))
    total_frames_b = int(cv2.VideoCapture(video_b_path).get(cv2.CAP_PROP_FRAME_COUNT))

    # Time range: start when both cameras have started (t >= max(bias_a, bias_b))
    t_start = max(bias_a, bias_b) + 0.1
    n_frames = int(duration_sec * FPS)
    writer = None
    frames_written = 0
    cap_a = cv2.VideoCapture(video_a_path)
    cap_b = cv2.VideoCapture(video_b_path)
    if not cap_a.isOpened() or not cap_b.isOpened():
        print("Could not open videos")
        sys.exit(1)

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "mtmc_long.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    for i in range(n_frames):
        t = t_start + i / FPS
        f_a = int((t - bias_a) * FPS)
        f_b = int((t - bias_b) * FPS)
        if f_a < 0 or f_a >= total_frames_a or f_b < 0 or f_b >= total_frames_b:
            continue
        cap_a.set(cv2.CAP_PROP_POS_FRAMES, f_a)
        cap_b.set(cv2.CAP_PROP_POS_FRAMES, f_b)
        ret_a, frame_a = cap_a.read()
        ret_b, frame_b = cap_b.read()
        if not ret_a or not ret_b:
            break
        id_to_bbox_a = frame_to_objects_at_frame(raw_a, f_a)
        id_to_bbox_b = frame_to_objects_at_frame(raw_b, f_b)
        vis_a = draw_mtmc_frame(frame_a, f_a, id_to_bbox_a, TARGET_H)
        vis_b = draw_mtmc_frame(frame_b, f_b, id_to_bbox_b, TARGET_H)
        sep = np.ones((TARGET_H, 24, 3), dtype=np.uint8) * 40
        row = np.hstack([vis_a, sep, vis_b])
        top = np.ones((44, row.shape[1], 3), dtype=np.uint8) * 50
        title = f"MTMC (time-aligned)  t={t:.1f}s  |  {cam_a} (left)  |  {cam_b} (right)  |  Same ID = same vehicle"
        if getattr(args, "non_overlapping", False):
            title = f"MTMC — Different roads, same cars  |  {title}"
        cv2.putText(top, title, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 2)
        row = np.vstack([top, row])
        if writer is None:
            writer = cv2.VideoWriter(out_path, fourcc, FPS, (row.shape[1], row.shape[0]))
        writer.write(row)
        frames_written += 1

    cap_a.release()
    cap_b.release()
    if writer is not None:
        writer.release()
    print(f"Saved: {out_path}")
    print(f"  {frames_written} frames ({frames_written / FPS:.1f} s) MTMC, time-aligned; same ID = same vehicle across cameras.")
    if getattr(args, "non_overlapping", False):
        print(f"  Output: {out_path} (non-overlapping pair)")


if __name__ == "__main__":
    main()
