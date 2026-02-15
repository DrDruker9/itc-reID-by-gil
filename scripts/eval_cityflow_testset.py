#!/usr/bin/env python3
"""
Run ReID-based MTMC on the full CityFlowV2 test set (S06, 6 cameras).

Loads per-camera tracklets from mtsc_*.txt, extracts embeddings with CLIP-SENet,
assigns global IDs via appearance similarity + travel-time gating, and saves:
  - results/eval_cityflow_testset.json (full result + predictions)
  - results/eval_cityflow_testset.txt  (submission format: CameraId Id FrameId X Y W H Xworld Yworld)

Usage:
  python scripts/eval_cityflow_testset.py \
      --data-root data/cityflow_v2/extracted \
      --ckpt checkpoints/clip_senet_cityflow.pth \
      --device cpu
"""
import argparse
import json
import os
import sys
from collections import defaultdict
from dataclasses import dataclass, field

import cv2
import numpy as np
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from scripts.eval_cityflow_2cam import (
    Tracklet,
    assign_global_times,
    extract_tracklet_embeddings,
    parse_bias,
)


def load_mtsc_tracklets(mtsc_path: str, cam_id: int, min_len: int = 5) -> list[Tracklet]:
    """
    Load tracklets from MOTChallenge-format mtsc file (frame, ID, left, top, width, height, ...).
    Uses local track ID as global_id placeholder; we reassign global_id later.
    """
    raw = defaultdict(dict)
    with open(mtsc_path) as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 6:
                continue
            frame_id = int(parts[0])
            track_id = int(parts[1])
            x, y, w, h = int(parts[2]), int(parts[3]), int(parts[4]), int(parts[5])
            raw[track_id][frame_id] = (x, y, w, h)

    tracklets = []
    for tid, frames_dict in raw.items():
        if len(frames_dict) < min_len:
            continue
        frame_ids = sorted(frames_dict.keys())
        tracklets.append(Tracklet(
            global_id=tid,  # placeholder; will be overwritten
            cam_id=cam_id,
            start_frame=frame_ids[0],
            end_frame=frame_ids[-1],
            num_detections=len(frame_ids),
            bboxes=dict(frames_dict),
        ))
    return tracklets


def assign_global_ids_greedy(
    all_tracklets: list[Tracklet],
    fps: float = 10.0,
    t_min: float = 0.5,
    t_max: float = 120.0,
    sim_threshold: float = 0.5,
) -> None:
    """
    Assign global_id to each tracklet via appearance + time gating.
    Uses greedy clustering: sort pairs by similarity, merge if same-vehicle (sim > thresh, time ok).
    Modifies tracklets in place (sets global_id).
    """
    n = len(all_tracklets)
    if n == 0:
        return

    # Embeddings and times
    embs = np.stack([t.embedding for t in all_tracklets])
    sim = embs @ embs.T  # (n, n)
    np.fill_diagonal(sim, -1)

    cam_ids = [t.cam_id for t in all_tracklets]
    start_t = np.array([t.start_time for t in all_tracklets])
    end_t = np.array([t.end_time for t in all_tracklets])

    # Union-find for global ID
    parent = list(range(n))

    def find(i):
        if parent[i] != i:
            parent[i] = find(parent[i])
        return parent[i]

    def union(i, j):
        pi, pj = find(i), find(j)
        if pi != pj:
            parent[pi] = pj

    # Time gate: allow link (i,j) only if different cams and dt in [t_min, t_max]
    # dt from cam A end to cam B start (vehicle travels A -> B)
    for i in range(n):
        for j in range(i + 1, n):
            if cam_ids[i] == cam_ids[j]:
                sim[i, j] = sim[j, i] = -1
                continue
            dt_ij = abs(start_t[j] - end_t[i])
            dt_ji = abs(start_t[i] - end_t[j])
            dt = min(dt_ij, dt_ji)
            if not (t_min <= dt <= t_max):
                sim[i, j] = sim[j, i] = -1

    # Greedy: take best pair, merge, repeat
    flat_idx = np.argsort(-sim.ravel())
    for idx in flat_idx:
        i, j = idx // n, idx % n
        if sim[i, j] < sim_threshold:
            break
        if find(i) != find(j):
            union(i, j)

    # Assign global_id from union-find root index (remap to 1-based consecutive)
    roots = [find(i) for i in range(n)]
    unique_roots = sorted(set(roots))
    root_to_gid = {r: g for g, r in enumerate(unique_roots, start=1)}
    for i, t in enumerate(all_tracklets):
        t.global_id = root_to_gid[roots[i]]


def build_predictions(all_tracklets: list[Tracklet], cam_id_to_str: dict) -> list[dict]:
    """One row per detection: CameraId, Id (global), FrameId, X, Y, Width, Height, Xworld, Yworld."""
    rows = []
    for t in all_tracklets:
        cam_str = cam_id_to_str.get(t.cam_id, f"c{t.cam_id:03d}")
        for frame_id, (x, y, w, h) in sorted(t.bboxes.items()):
            rows.append({
                "CameraId": cam_str,
                "Id": t.global_id,
                "FrameId": frame_id,
                "X": x,
                "Y": y,
                "Width": w,
                "Height": h,
                "Xworld": -1,
                "Yworld": -1,
            })
    return rows


def main():
    parser = argparse.ArgumentParser(description="CityFlowV2 test set MTMC evaluation")
    parser.add_argument("--data-root", required=True, help="Path to extracted CityFlow root")
    parser.add_argument("--ckpt", required=True, help="CLIP-SENet checkpoint .pth")
    parser.add_argument("--scene", default="S06", help="Test scene (default S06)")
    parser.add_argument("--mtsc", default="mtsc_tnt_mask_rcnn.txt", help="MTSC filename under mtsc/")
    parser.add_argument("--min-tracklet-len", type=int, default=5)
    parser.add_argument("--max-crops", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=320)
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda | mps")
    parser.add_argument("--t-min", type=float, default=0.5, help="Min travel time (s) for cross-cam link")
    parser.add_argument("--t-max", type=float, default=120.0, help="Max travel time (s)")
    parser.add_argument("--sim-threshold", type=float, default=0.5, help="Min cosine sim to link")
    parser.add_argument("--output-json", default=None, help="Output JSON (default: results/eval_cityflow_testset.json)")
    parser.add_argument("--output-txt", default=None, help="Output submission .txt (default: results/eval_cityflow_testset.txt)")
    args = parser.parse_args()

    data_root = os.path.abspath(args.data_root)
    split = "test"
    scene_dir = os.path.join(data_root, split, args.scene)
    timestamp_dir = os.path.join(data_root, "cam_timestamp")
    if not os.path.isdir(scene_dir):
        print(f"ERROR: Test scene not found: {scene_dir}")
        sys.exit(1)

    cameras = sorted([d for d in os.listdir(scene_dir) if d.startswith("c") and os.path.isdir(os.path.join(scene_dir, d))])
    if not cameras:
        print(f"ERROR: No cameras under {scene_dir}")
        sys.exit(1)

    biases = parse_bias(timestamp_dir, args.scene)
    fps = 10.0

    print("=" * 60)
    print("  CityFlowV2 Test Set MTMC Evaluation")
    print("=" * 60)
    print(f"  Scene   : {args.scene} ({split})")
    print(f"  Cameras : {cameras}")
    print(f"  Checkpoint : {os.path.basename(args.ckpt)}")
    print(f"  Device  : {args.device}")
    print("=" * 60)

    # Load tracklets per camera
    all_tracklets = []
    cam_id_to_str = {}
    for idx, cam in enumerate(cameras):
        cam_dir = os.path.join(scene_dir, cam)
        mtsc_path = os.path.join(cam_dir, "mtsc", args.mtsc)
        if not os.path.isfile(mtsc_path):
            print(f"  WARNING: {mtsc_path} not found; trying first mtsc_*.txt")
            mtsc_dir = os.path.join(cam_dir, "mtsc")
            if os.path.isdir(mtsc_dir):
                candidates = [f for f in os.listdir(mtsc_dir) if f.startswith("mtsc_") and f.endswith(".txt")]
                if not candidates:
                    print(f"  Skip {cam}: no mtsc file")
                    continue
                mtsc_path = os.path.join(mtsc_dir, sorted(candidates)[0])
        video_path = os.path.join(cam_dir, "vdo.avi")
        if not os.path.isfile(video_path):
            print(f"  Skip {cam}: no vdo.avi")
            continue

        tracklets = load_mtsc_tracklets(mtsc_path, idx, min_len=args.min_tracklet_len)
        bias = biases.get(cam, 0.0)
        assign_global_times(tracklets, bias, fps)
        cam_id_to_str[idx] = cam
        all_tracklets.extend(tracklets)

    if not all_tracklets:
        print("ERROR: No tracklets loaded.")
        sys.exit(1)

    print(f"\n[1/4] Loaded {len(all_tracklets)} tracklets across {len(cameras)} cameras")

    # Feature extractor
    from mtmc_product.feature_extractor import FeatureExtractor
    fe = FeatureExtractor(
        checkpoint_path=args.ckpt,
        image_size=args.image_size,
        device=args.device,
    )

    # Extract embeddings per camera (each has its own video)
    print("\n[2/4] Extracting embeddings ...")
    start = 0
    for cam in cameras:
        cam_dir = os.path.join(scene_dir, cam)
        video_path = os.path.join(cam_dir, "vdo.avi")
        if not os.path.isfile(video_path):
            continue
        tracklets_cam = [t for t in all_tracklets if cam_id_to_str.get(t.cam_id) == cam]
        if not tracklets_cam:
            continue
        print(f"  {cam}: {len(tracklets_cam)} tracklets")
        extract_tracklet_embeddings(
            tracklets_cam, video_path, fe,
            max_crops=args.max_crops,
            batch_size=args.batch_size,
        )
        for t in tracklets_cam:
            if t.embedding is None:
                t.embedding = np.zeros(2048, dtype=np.float32)

    # Assign global IDs (preserve local track id for JSON)
    for t in all_tracklets:
        t.local_track_id = t.global_id  # from mtsc file
    print("\n[3/4] Assigning global IDs (appearance + time gate) ...")
    assign_global_ids_greedy(
        all_tracklets,
        fps=fps,
        t_min=args.t_min,
        t_max=args.t_max,
        sim_threshold=args.sim_threshold,
    )
    num_global = len(set(t.global_id for t in all_tracklets))
    print(f"  Assigned {num_global} global IDs")

    # Build predictions
    print("\n[4/4] Building output ...")
    predictions = build_predictions(all_tracklets, cam_id_to_str)

    out_json = args.output_json or os.path.join(PROJECT_ROOT, "results", "eval_cityflow_testset.json")
    out_txt = args.output_txt or os.path.join(PROJECT_ROOT, "results", "eval_cityflow_testset.txt")
    os.makedirs(os.path.dirname(out_json), exist_ok=True)

    # JSON: summary + tracklets (compact) + predictions
    tracklet_summary = []
    for t in all_tracklets:
        tracklet_summary.append({
            "camera_id": cam_id_to_str.get(t.cam_id, str(t.cam_id)),
            "local_track_id": getattr(t, "local_track_id", None),
            "global_id": t.global_id,
            "start_frame": t.start_frame,
            "end_frame": t.end_frame,
            "num_detections": t.num_detections,
            "start_time": t.start_time,
            "end_time": t.end_time,
        })

    result = {
        "dataset": "CityFlowV2",
        "split": split,
        "scene": args.scene,
        "cameras": cameras,
        "checkpoint": os.path.basename(args.ckpt),
        "fps": fps,
        "num_tracklets": len(all_tracklets),
        "num_global_ids": num_global,
        "num_predictions": len(predictions),
        "config": {
            "t_min": args.t_min,
            "t_max": args.t_max,
            "sim_threshold": args.sim_threshold,
        },
        "tracklets": tracklet_summary,
        "predictions": predictions,
    }
    with open(out_json, "w") as f:
        json.dump(result, f, indent=2)
    print(f"  Saved JSON: {out_json}")

    # Submission .txt: space- or comma-separated per AIC eval
    with open(out_txt, "w") as f:
        for row in predictions:
            f.write(f"{row['CameraId']} {row['Id']} {row['FrameId']} {row['X']} {row['Y']} {row['Width']} {row['Height']} {row['Xworld']} {row['Yworld']}\n")
    print(f"  Saved submission: {out_txt}")
    print("Done.")


if __name__ == "__main__":
    main()
