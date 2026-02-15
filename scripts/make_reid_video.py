#!/usr/bin/env python3
"""
Render a short side-by-side video where the same track ID (global ID) is shown on the same
vehicle in two cameras (CityFlowV2 train S01, c001 & c002). Proves re-ID: same ID on same car.
"""
import os
import sys
from collections import defaultdict

import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT = os.path.join(PROJECT_ROOT, "data", "cityflow_v2", "extracted")
OUT_DIR = os.path.join(PROJECT_ROOT, "results", "reid_example_c001_c002")
FPS = 10
MAX_FRAMES = 60  # 6 seconds per camera
TARGET_H = 360
GREEN = (0, 255, 0)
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


def draw_id_on_frame(frame, frame_id, id_to_bbox, highlight_id, target_h):
    """Draw all boxes; highlight and label the chosen ID."""
    out = frame.copy()
    for tid, bbox in id_to_bbox.items():
        x, y, w, h = bbox
        is_highlight = tid == highlight_id
        color = GREEN if is_highlight else (128, 128, 128)
        thickness = 3 if is_highlight else 1
        cv2.rectangle(out, (x, y), (x + w, y + h), color, thickness)
        label = f"ID {tid}"
        if is_highlight:
            label = f"ID {tid} (same vehicle)"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(out, (x, y - th - 10), (x + tw + 6, y), color, -1)
        cv2.putText(out, label, (x + 2, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    # Frame index
    cv2.putText(out, f"Frame {frame_id}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, WHITE, 2)
    cv2.putText(out, f"Frame {frame_id}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 1)
    # Resize to target height
    h, w = out.shape[:2]
    r = target_h / h
    out = cv2.resize(out, (int(w * r), target_h))
    return out


def get_frame_to_objects(raw, track_id):
    """For one track_id, return dict frame -> (x,y,w,h)."""
    return raw.get(track_id, {})


def main():
    split, scene = "train", "S01"
    cam_a, cam_b = "c001", "c002"
    scene_dir = os.path.join(DATA_ROOT, split, scene)
    gt_a_path = os.path.join(scene_dir, cam_a, "gt", "gt.txt")
    gt_b_path = os.path.join(scene_dir, cam_b, "gt", "gt.txt")
    video_a_path = os.path.join(scene_dir, cam_a, "vdo.avi")
    video_b_path = os.path.join(scene_dir, cam_b, "vdo.avi")

    for p in [gt_a_path, gt_b_path, video_a_path, video_b_path]:
        if not os.path.isfile(p):
            print(f"Missing: {p}")
            sys.exit(1)

    raw_a = load_gt(gt_a_path)
    raw_b = load_gt(gt_b_path)
    shared = set(raw_a.keys()) & set(raw_b.keys())
    if not shared:
        print("No shared IDs")
        sys.exit(1)
    chosen_id = sorted(shared)[0]
    for gid in sorted(shared):
        if len(raw_a[gid]) >= 10 and len(raw_b[gid]) >= 10:
            chosen_id = gid
            break

    frames_a = sorted(raw_a[chosen_id].keys())
    frames_b = sorted(raw_b[chosen_id].keys())
    # Take a segment from the middle
    n = min(MAX_FRAMES, len(frames_a), len(frames_b))
    start_a = (len(frames_a) - n) // 2
    start_b = (len(frames_b) - n) // 2
    frames_a = frames_a[start_a : start_a + n]
    frames_b = frames_b[start_b : start_b + n]

    # Build frame -> {track_id: bbox} for each frame in frame_list
    def segment_gt(raw, frame_list):
        out = {}
        for f in frame_list:
            out[f] = {tid: bboxes[f] for tid, bboxes in raw.items() if f in bboxes}
        return out

    seg_a = segment_gt(raw_a, frames_a)
    seg_b = segment_gt(raw_b, frames_b)

    cap_a = cv2.VideoCapture(video_a_path)
    cap_b = cv2.VideoCapture(video_b_path)
    if not cap_a.isOpened() or not cap_b.isOpened():
        print("Could not open videos")
        sys.exit(1)

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, "reid_same_track_id.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = None

    for i in range(n):
        fa, fb = frames_a[i], frames_b[i]
        # Seek and read
        cap_a.set(cv2.CAP_PROP_POS_FRAMES, fa)
        cap_b.set(cv2.CAP_PROP_POS_FRAMES, fb)
        ret_a, frame_a = cap_a.read()
        ret_b, frame_b = cap_b.read()
        if not ret_a or not ret_b:
            break
        id_to_bbox_a = seg_a.get(fa, {})
        id_to_bbox_b = seg_b.get(fb, {})
        vis_a = draw_id_on_frame(frame_a, fa, id_to_bbox_a, chosen_id, TARGET_H)
        vis_b = draw_id_on_frame(frame_b, fb, id_to_bbox_b, chosen_id, TARGET_H)
        # Ensure same height
        assert vis_a.shape[0] == TARGET_H and vis_b.shape[0] == TARGET_H
        sep = np.ones((TARGET_H, 30, 3), dtype=np.uint8) * 40
        row = np.hstack([vis_a, sep, vis_b])
        # Top bar
        top = np.ones((50, row.shape[1], 3), dtype=np.uint8) * 50
        cv2.putText(top, f"Same vehicle: Global ID {chosen_id}  |  Camera {cam_a} (left)  |  Camera {cam_b} (right)",
                    (15, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, WHITE, 2)
        row = np.vstack([top, row])
        if writer is None:
            writer = cv2.VideoWriter(out_path, fourcc, FPS, (row.shape[1], row.shape[0]))
        writer.write(row)

    cap_a.release()
    cap_b.release()
    if writer is not None:
        writer.release()
    print(f"Saved: {out_path}")
    print(f"  Global ID {chosen_id} shown on both cameras for {n} frames ({n / FPS:.1f} s)")


if __name__ == "__main__":
    main()
