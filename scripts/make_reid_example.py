#!/usr/bin/env python3
"""
Extract one cross-camera re-ID example from CityFlowV2 training (S01, c001 & c002).
Reads GT, picks one shared vehicle ID, extracts one crop from each camera, saves side-by-side image.
"""
import os
import sys
from collections import defaultdict

import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT = os.path.join(PROJECT_ROOT, "data", "cityflow_v2", "extracted")
OUT_DIR = os.path.join(PROJECT_ROOT, "results", "reid_example_c001_c002")


def load_gt(gt_path):
    """MOT format: frame, id, x, y, w, h, ... -> dict[id -> {frame: (x,y,w,h)}]"""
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


def extract_crop_at(video_path, frame_id, bbox, pad=2):
    """Extract BGR crop from video at frame_id with bbox (x,y,w,h). Optional pad."""
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
    ret, frame = cap.read()
    cap.release()
    if not ret or frame is None:
        return None
    x, y, w, h = bbox
    H, W = frame.shape[:2]
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(W, x + w + pad)
    y2 = min(H, y + h + pad)
    return frame[y1:y2, x1:x2].copy()


def main():
    split, scene = "train", "S01"
    cam_a, cam_b = "c001", "c002"
    scene_dir = os.path.join(DATA_ROOT, split, scene)
    gt_a = os.path.join(scene_dir, cam_a, "gt", "gt.txt")
    gt_b = os.path.join(scene_dir, cam_b, "gt", "gt.txt")
    video_a = os.path.join(scene_dir, cam_a, "vdo.avi")
    video_b = os.path.join(scene_dir, cam_b, "vdo.avi")

    for p in [gt_a, gt_b, video_a, video_b]:
        if not os.path.isfile(p) and not os.path.isdir(os.path.dirname(p)):
            print(f"Missing: {p}")
            sys.exit(1)

    raw_a = load_gt(gt_a)
    raw_b = load_gt(gt_b)
    shared_ids = set(raw_a.keys()) & set(raw_b.keys())
    if not shared_ids:
        print("No shared IDs between c001 and c002")
        sys.exit(1)

    # Pick first shared ID with enough frames in both
    chosen_id = None
    for gid in sorted(shared_ids):
        if len(raw_a[gid]) >= 3 and len(raw_b[gid]) >= 3:
            chosen_id = gid
            break
    if chosen_id is None:
        chosen_id = sorted(shared_ids)[0]

    # One frame from the middle of each track
    frames_a = sorted(raw_a[chosen_id].keys())
    frames_b = sorted(raw_b[chosen_id].keys())
    idx_a = len(frames_a) // 2
    idx_b = len(frames_b) // 2
    frame_a = frames_a[idx_a]
    frame_b = frames_b[idx_b]
    bbox_a = raw_a[chosen_id][frame_a]
    bbox_b = raw_b[chosen_id][frame_b]

    crop_a = extract_crop_at(video_a, frame_a, bbox_a)
    crop_b = extract_crop_at(video_b, frame_b, bbox_b)
    if crop_a is None or crop_b is None:
        print("Failed to extract crops")
        sys.exit(1)

    # Resize to same height for side-by-side
    target_h = 200
    r_a = target_h / crop_a.shape[0]
    r_b = target_h / crop_b.shape[0]
    crop_a = cv2.resize(crop_a, (int(crop_a.shape[1] * r_a), target_h))
    crop_b = cv2.resize(crop_b, (int(crop_b.shape[1] * r_b), target_h))

    # Side-by-side with labels
    pad = 20
    font = cv2.FONT_HERSHEY_SIMPLEX
    h_label = 30
    canvas_a = np.ones((target_h + h_label + pad * 2, crop_a.shape[1] + pad * 2, 3), dtype=np.uint8) * 255
    canvas_b = np.ones((target_h + h_label + pad * 2, crop_b.shape[1] + pad * 2, 3), dtype=np.uint8) * 255
    canvas_a[pad : pad + target_h, pad : pad + crop_a.shape[1]] = crop_a
    canvas_b[pad : pad + target_h, pad : pad + crop_b.shape[1]] = crop_b
    cv2.putText(canvas_a, f"Camera {cam_a}  Frame {frame_a}", (5, target_h + h_label), font, 0.5, (0, 0, 0), 1)
    cv2.putText(canvas_b, f"Camera {cam_b}  Frame {frame_b}", (5, target_h + h_label), font, 0.5, (0, 0, 0), 1)
    combined = np.hstack([canvas_a, np.ones((canvas_a.shape[0], 20, 3), dtype=np.uint8) * 200, canvas_b])
    title = f"Same vehicle (GT ID {chosen_id})  --  Re-identified across cameras"
    top = np.ones((40, combined.shape[1], 3), dtype=np.uint8) * 255
    cv2.putText(top, title, (10, 28), font, 0.6, (0, 0, 0), 1)
    combined = np.vstack([top, combined])

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, "reid_example_same_vehicle.jpg")
    cv2.imwrite(out_path, combined)
    print(f"Saved: {out_path}")
    print(f"  Vehicle ID (GT): {chosen_id}")
    print(f"  {cam_a}: frame {frame_a}, bbox {bbox_a}")
    print(f"  {cam_b}: frame {frame_b}, bbox {bbox_b}")


if __name__ == "__main__":
    main()
