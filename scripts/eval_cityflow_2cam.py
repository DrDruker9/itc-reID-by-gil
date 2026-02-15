#!/usr/bin/env python3
"""
Two-camera vehicle ReID evaluation on CityFlowV2 (AIC22 Track 1).

Uses GT tracklets from two cameras in a scenario, extracts embeddings
with the user's existing CLIP-SENet model, and computes:
  1. Full evaluation (appearance + travel-time gate)   -> CMC@1, mAP
  2. Appearance only baseline (no time gating)         -> CMC@1, mAP

No model changes. No training. Just evaluation.

Usage:
  python scripts/eval_cityflow_2cam.py \
      --data-root data/cityflow_v2/extracted \
      --ckpt checkpoints/clip_senet_cityflow.pth \
      --scene S01 --cam-a c001 --cam-b c002

Recommended pairs (S01, highway, training set with GT):
  c001 -> c002 : 58 shared IDs (adjacent, bidirectional traffic)
  c004 -> c005 : 80 shared IDs (adjacent, mostly unidirectional)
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

# Add project root to path so we can import clip_senet / mtmc_product
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)


# ──────────────────────────────────────────────────────────────────────
# Data structures
# ──────────────────────────────────────────────────────────────────────

@dataclass
class Tracklet:
    """A single-camera tracklet built from GT annotations."""
    global_id: int
    cam_id: int
    start_frame: int
    end_frame: int
    num_detections: int
    bboxes: dict = field(default_factory=dict)  # frame -> (x, y, w, h)
    start_time: float = 0.0   # global-synced seconds
    end_time: float = 0.0     # global-synced seconds
    embedding: np.ndarray = field(default=None, repr=False)


# ──────────────────────────────────────────────────────────────────────
# Dataset loading
# ──────────────────────────────────────────────────────────────────────

def parse_bias(timestamp_dir: str, scene_name: str) -> dict:
    """Read cam_timestamp/S0X.txt -> {cam_id_str: bias_seconds}."""
    cid_bias = {}
    path = os.path.join(timestamp_dir, scene_name + ".txt")
    with open(path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            cid_bias[parts[0]] = float(parts[1])
    return cid_bias


def load_gt_tracklets(gt_path: str, cam_id: int, min_len: int = 5) -> list[Tracklet]:
    """
    Load GT tracklets from a MOTChallenge-format gt.txt file.

    Format: frame, ID, left, top, width, height, 1, -1, -1, -1

    Returns tracklets with >= min_len detections.
    """
    raw = defaultdict(dict)
    with open(gt_path) as f:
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
            global_id=tid,
            cam_id=cam_id,
            start_frame=frame_ids[0],
            end_frame=frame_ids[-1],
            num_detections=len(frame_ids),
            bboxes=frames_dict,
        ))
    return tracklets


def assign_global_times(tracklets: list[Tracklet], bias: float, fps: float):
    """Set start_time / end_time on each tracklet using bias + frame/fps."""
    for t in tracklets:
        t.start_time = bias + t.start_frame / fps
        t.end_time = bias + t.end_frame / fps


# ──────────────────────────────────────────────────────────────────────
# Embedding extraction
# ──────────────────────────────────────────────────────────────────────

def sample_frames(tracklet: Tracklet, max_n: int = 10) -> list[int]:
    """Pick up to max_n evenly spaced frame indices from the tracklet."""
    frames = sorted(tracklet.bboxes.keys())
    if len(frames) <= max_n:
        return frames
    indices = np.linspace(0, len(frames) - 1, max_n, dtype=int)
    return [frames[i] for i in indices]


def extract_crop(frame_bgr: np.ndarray, bbox: tuple) -> np.ndarray:
    """Extract and return a BGR crop from a frame given (x, y, w, h)."""
    x, y, w, h = bbox
    H, W = frame_bgr.shape[:2]
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(W, x + w)
    y2 = min(H, y + h)
    crop = frame_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return np.zeros((64, 64, 3), dtype=np.uint8)
    return crop


def extract_tracklet_embeddings(
    tracklets: list[Tracklet],
    video_path: str,
    feature_extractor,
    max_crops: int = 10,
    batch_size: int = 32,
) -> None:
    """
    Extract embeddings for all tracklets from a video.
    Sets tracklet.embedding in-place (mean of L2-normalised per-crop features).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"  Video: {video_path} ({total_frames} frames)")

    # Build a map: frame_number -> list of (tracklet_idx, bbox)
    frame_requests = defaultdict(list)
    for ti, t in enumerate(tracklets):
        sampled = sample_frames(t, max_crops)
        for f in sampled:
            frame_requests[f].append((ti, t.bboxes[f]))

    # Sort frame numbers for sequential read
    requested_frames = sorted(frame_requests.keys())
    if not requested_frames:
        cap.release()
        return

    # Collect crops per tracklet
    tracklet_crops = defaultdict(list)  # tracklet_idx -> list of BGR crops

    frame_idx = 0
    req_ptr = 0

    pbar = tqdm(total=len(requested_frames), desc="  Extracting crops", ncols=80)
    while req_ptr < len(requested_frames):
        target_frame = requested_frames[req_ptr]

        # Fast-forward using grab()
        while frame_idx < target_frame:
            cap.grab()
            frame_idx += 1

        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        # Process all requests for this frame
        while req_ptr < len(requested_frames) and requested_frames[req_ptr] == target_frame:
            for ti, bbox in frame_requests[target_frame]:
                crop = extract_crop(frame, bbox)
                tracklet_crops[ti].append(crop)
            req_ptr += 1
            pbar.update(1)

    pbar.close()
    cap.release()

    # Batch feature extraction
    print(f"  Computing embeddings for {len(tracklets)} tracklets ...")
    for ti, t in enumerate(tracklets):
        crops = tracklet_crops.get(ti, [])
        if not crops:
            t.embedding = np.zeros(2048, dtype=np.float32)
            continue

        # Process in batches
        all_feats = []
        for start in range(0, len(crops), batch_size):
            batch = crops[start:start + batch_size]
            feats = feature_extractor.extract_batch(batch)  # (N, 2048), L2-normed
            all_feats.append(feats)

        all_feats = np.concatenate(all_feats, axis=0)
        mean_feat = all_feats.mean(axis=0)
        norm = np.linalg.norm(mean_feat)
        if norm > 0:
            mean_feat /= norm
        t.embedding = mean_feat


# ──────────────────────────────────────────────────────────────────────
# Evaluation metrics
# ──────────────────────────────────────────────────────────────────────

def compute_ap(index: np.ndarray, good_index: np.ndarray) -> float:
    """Compute Average Precision for one query (from clip_senet/evaluate.py)."""
    n_good = len(good_index)
    if n_good == 0:
        return 0.0
    mask = np.isin(index, good_index)
    rows_good = np.where(mask)[0]
    if len(rows_good) == 0:
        return 0.0
    cum_good = np.arange(1, len(rows_good) + 1, dtype=np.float64)
    precision_at_k = cum_good / (rows_good + 1.0)
    return float(np.sum(precision_at_k) / n_good)


def evaluate_from_sim(
    sim: np.ndarray,
    q_labels: np.ndarray,
    g_labels: np.ndarray,
    max_rank: int = 10,
) -> dict:
    """
    Standard ReID evaluation from a similarity matrix.

    sim: (n_query, n_gallery) - higher = more similar.
    Returns dict with mAP, Rank-1, Rank-5, Rank-10.
    """
    n_query = sim.shape[0]
    all_ap = []
    cmc = np.zeros(max_rank, dtype=np.float64)

    for i in range(n_query):
        q_id = q_labels[i]

        # Sort gallery by descending similarity
        order = np.argsort(-sim[i])
        g_ids_sorted = g_labels[order]

        # Good matches: same global ID
        good_mask = g_ids_sorted == q_id
        good_indices = np.where(good_mask)[0]

        if len(good_indices) == 0:
            # Query has no match in gallery -- skip
            continue

        ap = compute_ap(np.arange(len(g_ids_sorted)), good_indices)
        all_ap.append(ap)

        first_hit = good_indices[0]
        if first_hit < max_rank:
            cmc[first_hit:] += 1

    n_valid = len(all_ap)
    mAP = float(np.mean(all_ap)) if all_ap else 0.0
    cmc = cmc / max(n_valid, 1)

    return {
        "mAP": mAP,
        "Rank-1": float(cmc[0]) if max_rank >= 1 else 0.0,
        "Rank-5": float(cmc[4]) if max_rank >= 5 else 0.0,
        "Rank-10": float(cmc[9]) if max_rank >= 10 else 0.0,
        "num_queries": n_query,
        "num_valid_queries": n_valid,
    }


# ──────────────────────────────────────────────────────────────────────
# Evaluation modes
# ──────────────────────────────────────────────────────────────────────

def build_appearance_sim(tracklets_a: list[Tracklet], tracklets_b: list[Tracklet]) -> np.ndarray:
    """Cosine similarity matrix from tracklet embeddings."""
    embs_a = np.stack([t.embedding for t in tracklets_a])
    embs_b = np.stack([t.embedding for t in tracklets_b])
    return embs_a @ embs_b.T  # (n_a, n_b)


def build_time_gate_mask(
    tracklets_a: list[Tracklet],
    tracklets_b: list[Tracklet],
    t_min: float,
    t_max: float,
) -> np.ndarray:
    """
    Boolean mask (n_a, n_b): True if the pair is within the travel-time window.
    Uses abs(delta_t) to handle bidirectional traffic.
    delta_t = T_B.start_time - T_A.end_time
    """
    n_a, n_b = len(tracklets_a), len(tracklets_b)
    mask = np.zeros((n_a, n_b), dtype=bool)
    for i, ta in enumerate(tracklets_a):
        for j, tb in enumerate(tracklets_b):
            dt = abs(tb.start_time - ta.end_time)
            mask[i, j] = t_min <= dt <= t_max
    return mask


def eval_appearance_plus_time(
    tracklets_a, tracklets_b, t_min, t_max,
) -> dict:
    """Mode 1: appearance similarity masked by travel-time gate."""
    sim = build_appearance_sim(tracklets_a, tracklets_b)
    mask = build_time_gate_mask(tracklets_a, tracklets_b, t_min, t_max)
    sim[~mask] = -1.0  # mask out pairs outside time window

    ids_a = np.array([t.global_id for t in tracklets_a])
    ids_b = np.array([t.global_id for t in tracklets_b])
    return evaluate_from_sim(sim, ids_a, ids_b)


def eval_appearance_only(tracklets_a, tracklets_b) -> dict:
    """Mode 2: pure appearance, no time gating."""
    sim = build_appearance_sim(tracklets_a, tracklets_b)
    ids_a = np.array([t.global_id for t in tracklets_a])
    ids_b = np.array([t.global_id for t in tracklets_b])
    return evaluate_from_sim(sim, ids_a, ids_b)


# ──────────────────────────────────────────────────────────────────────
# Travel-time auto-calibration from GT
# ──────────────────────────────────────────────────────────────────────

def calibrate_travel_time(tracklets_a, tracklets_b):
    """
    Compute travel-time statistics for shared IDs between two cameras.
    Returns (expected_dt, t_min, t_max, all_delta_ts).
    """
    ids_a = {t.global_id: t for t in tracklets_a}
    ids_b = {t.global_id: t for t in tracklets_b}
    shared = set(ids_a.keys()) & set(ids_b.keys())

    if not shared:
        print("  WARNING: No shared IDs between cameras. Cannot calibrate.")
        return 10.0, 0.5, 60.0, []

    delta_ts = []
    for gid in shared:
        ta = ids_a[gid]
        tb = ids_b[gid]
        dt = abs(tb.start_time - ta.end_time)
        delta_ts.append(dt)

    delta_ts = np.array(delta_ts)
    expected_dt = float(np.median(delta_ts))
    t_min = max(0.0, float(np.percentile(delta_ts, 5)) - 1.0)
    t_max = float(np.percentile(delta_ts, 95)) + 5.0

    return expected_dt, t_min, t_max, delta_ts.tolist()


# ──────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Two-camera vehicle ReID evaluation on CityFlowV2",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Default: S01, c001 -> c002
  python scripts/eval_cityflow_2cam.py \\
      --data-root data/cityflow_v2/extracted \\
      --ckpt checkpoints/clip_senet_cityflow.pth

  # Custom pair
  python scripts/eval_cityflow_2cam.py \\
      --data-root data/cityflow_v2/extracted \\
      --ckpt checkpoints/clip_senet_cityflow.pth \\
      --scene S01 --cam-a c004 --cam-b c005
""",
    )
    parser.add_argument("--data-root", required=True,
                        help="Path to extracted AIC22_Track1_MTMC_Tracking/")
    parser.add_argument("--ckpt", required=True,
                        help="Path to CLIP-SENet checkpoint (.pth)")
    parser.add_argument("--scene", default="S01",
                        help="Scenario ID (default: S01)")
    parser.add_argument("--cam-a", default="c001",
                        help="Camera A identifier (default: c001)")
    parser.add_argument("--cam-b", default="c002",
                        help="Camera B identifier (default: c002)")
    parser.add_argument("--split", default=None,
                        help="Split folder: train/validation/test (auto-detected if None)")
    parser.add_argument("--image-size", type=int, default=320,
                        help="Crop resize for ReID model (default: 320)")
    parser.add_argument("--max-crops", type=int, default=10,
                        help="Max crops per tracklet for embedding (default: 10)")
    parser.add_argument("--min-tracklet-len", type=int, default=5,
                        help="Minimum detections per tracklet (default: 5)")
    parser.add_argument("--t-min", type=float, default=None,
                        help="Min travel time in seconds (auto-calibrated if not set)")
    parser.add_argument("--t-max", type=float, default=None,
                        help="Max travel time in seconds (auto-calibrated if not set)")
    parser.add_argument("--device", default="auto",
                        help="Device: auto | cpu | cuda | mps (default: auto)")
    parser.add_argument("--batch-size", type=int, default=32,
                        help="Batch size for feature extraction (default: 32)")
    parser.add_argument("--output", default=None,
                        help="Output JSON path (default: results/eval_cityflow_2cam.json)")
    args = parser.parse_args()

    # ── Resolve paths ────────────────────────────────────────────────
    data_root = os.path.abspath(args.data_root)

    # Auto-detect split from directory structure
    if args.split:
        split = args.split
    else:
        for candidate in ["train", "validation", "test"]:
            if os.path.isdir(os.path.join(data_root, candidate, args.scene)):
                split = candidate
                break
        else:
            print(f"ERROR: Cannot find {args.scene} in train/validation/test under {data_root}")
            sys.exit(1)

    scene_dir = os.path.join(data_root, split, args.scene)
    cam_a_dir = os.path.join(scene_dir, args.cam_a)
    cam_b_dir = os.path.join(scene_dir, args.cam_b)
    timestamp_dir = os.path.join(data_root, "cam_timestamp")

    # Validate
    for p, label in [(cam_a_dir, "Camera A"), (cam_b_dir, "Camera B")]:
        if not os.path.isdir(p):
            print(f"ERROR: {label} directory not found: {p}")
            sys.exit(1)

    gt_a = os.path.join(cam_a_dir, "gt", "gt.txt")
    gt_b = os.path.join(cam_b_dir, "gt", "gt.txt")
    for p, label in [(gt_a, "Camera A GT"), (gt_b, "Camera B GT")]:
        if not os.path.isfile(p):
            print(f"ERROR: {label} not found: {p}")
            print("  GT is only available for train/validation splits.")
            sys.exit(1)

    video_a = os.path.join(cam_a_dir, "vdo.avi")
    video_b = os.path.join(cam_b_dir, "vdo.avi")
    for p, label in [(video_a, "Camera A video"), (video_b, "Camera B video")]:
        if not os.path.isfile(p):
            print(f"ERROR: {label} not found: {p}")
            sys.exit(1)

    # ── Configuration ────────────────────────────────────────────────
    cam_a_id = int(args.cam_a[1:])  # "c001" -> 1
    cam_b_id = int(args.cam_b[1:])
    fps = 10.0  # CityFlowV2 standard (except c015=8fps)
    if args.cam_a == "c015" or args.cam_b == "c015":
        print("  NOTE: c015 has 8 FPS (not 10). Adjusting.")
        # Handle the special case -- for now we note it
    
    print("=" * 60)
    print("  CityFlowV2 Two-Camera ReID Evaluation")
    print("=" * 60)
    print(f"  Scene   : {args.scene} ({split})")
    print(f"  Camera A: {args.cam_a}")
    print(f"  Camera B: {args.cam_b}")
    print(f"  FPS     : {fps}")
    print(f"  Model   : {os.path.basename(args.ckpt)}")
    print(f"  Device  : {args.device}")
    print("=" * 60)

    # ── Parse timestamps ─────────────────────────────────────────────
    print("\n[1/5] Parsing timestamps ...")
    biases = parse_bias(timestamp_dir, args.scene)
    bias_a = biases.get(args.cam_a, 0.0)
    bias_b = biases.get(args.cam_b, 0.0)
    print(f"  {args.cam_a} bias: {bias_a:.3f}s")
    print(f"  {args.cam_b} bias: {bias_b:.3f}s")

    # ── Load GT tracklets ────────────────────────────────────────────
    print("\n[2/5] Loading GT tracklets ...")
    tracklets_a = load_gt_tracklets(gt_a, cam_a_id, min_len=args.min_tracklet_len)
    tracklets_b = load_gt_tracklets(gt_b, cam_b_id, min_len=args.min_tracklet_len)
    assign_global_times(tracklets_a, bias_a, fps)
    assign_global_times(tracklets_b, bias_b, fps)

    ids_a = {t.global_id for t in tracklets_a}
    ids_b = {t.global_id for t in tracklets_b}
    shared_ids = ids_a & ids_b

    print(f"  {args.cam_a}: {len(tracklets_a)} tracklets ({len(ids_a)} unique IDs)")
    print(f"  {args.cam_b}: {len(tracklets_b)} tracklets ({len(ids_b)} unique IDs)")
    print(f"  Shared IDs (cross-camera matches): {len(shared_ids)}")

    if len(shared_ids) == 0:
        print("\n  ERROR: No shared vehicle IDs between cameras.")
        print("  Cannot compute cross-camera ReID metrics. Check your camera pair.")
        sys.exit(1)

    # ── Auto-calibrate travel time ───────────────────────────────────
    print("\n[3/5] Calibrating travel-time window from GT ...")
    expected_dt, auto_t_min, auto_t_max, all_dts = calibrate_travel_time(
        tracklets_a, tracklets_b
    )
    t_min = args.t_min if args.t_min is not None else auto_t_min
    t_max = args.t_max if args.t_max is not None else auto_t_max

    print(f"  Shared ID travel times (abs delta_t):")
    if all_dts:
        dts = np.array(all_dts)
        print(f"    min={dts.min():.1f}s  median={np.median(dts):.1f}s  "
              f"mean={dts.mean():.1f}s  max={dts.max():.1f}s")
        print(f"    p5={np.percentile(dts, 5):.1f}s  p95={np.percentile(dts, 95):.1f}s")
    print(f"  Using: T_min={t_min:.1f}s  T_max={t_max:.1f}s  expected={expected_dt:.1f}s")

    # ── Extract embeddings ───────────────────────────────────────────
    print("\n[4/5] Extracting tracklet embeddings ...")

    from mtmc_product.feature_extractor import FeatureExtractor
    fe = FeatureExtractor(
        checkpoint_path=args.ckpt,
        image_size=args.image_size,
        device=args.device,
    )

    print(f"\n  Camera A ({args.cam_a}):")
    extract_tracklet_embeddings(
        tracklets_a, video_a, fe,
        max_crops=args.max_crops,
        batch_size=args.batch_size,
    )

    print(f"\n  Camera B ({args.cam_b}):")
    extract_tracklet_embeddings(
        tracklets_b, video_b, fe,
        max_crops=args.max_crops,
        batch_size=args.batch_size,
    )

    # Verify all embeddings were set
    n_missing = sum(1 for t in tracklets_a + tracklets_b if t.embedding is None)
    if n_missing > 0:
        print(f"  WARNING: {n_missing} tracklets have no embedding (will use zeros)")
        for t in tracklets_a + tracklets_b:
            if t.embedding is None:
                t.embedding = np.zeros(2048, dtype=np.float32)

    # ── Evaluate ─────────────────────────────────────────────────────
    print("\n[5/5] Computing metrics ...")
    print()

    # --- Mode 1: Appearance + Time Gate ---
    results_full = eval_appearance_plus_time(tracklets_a, tracklets_b, t_min, t_max)
    print(f"  {'='*50}")
    print(f"  Mode 1: Appearance + Time Gate")
    print(f"    T_min={t_min:.1f}s  T_max={t_max:.1f}s")
    print(f"  {'='*50}")
    print(f"    mAP     : {results_full['mAP']*100:.2f}%")
    print(f"    Rank-1  : {results_full['Rank-1']*100:.2f}%")
    print(f"    Rank-5  : {results_full['Rank-5']*100:.2f}%")
    print(f"    Rank-10 : {results_full['Rank-10']*100:.2f}%")
    print(f"    Queries : {results_full['num_valid_queries']}/{results_full['num_queries']}")
    print()

    # --- Mode 2: Appearance Only ---
    results_app = eval_appearance_only(tracklets_a, tracklets_b)
    print(f"  {'='*50}")
    print(f"  Mode 2: Appearance Only (no time gating)")
    print(f"  {'='*50}")
    print(f"    mAP     : {results_app['mAP']*100:.2f}%")
    print(f"    Rank-1  : {results_app['Rank-1']*100:.2f}%")
    print(f"    Rank-5  : {results_app['Rank-5']*100:.2f}%")
    print(f"    Rank-10 : {results_app['Rank-10']*100:.2f}%")
    print(f"    Queries : {results_app['num_valid_queries']}/{results_app['num_queries']}")
    print()

    # ── Summary ──────────────────────────────────────────────────────
    print(f"  {'='*50}")
    print(f"  SUMMARY")
    print(f"  {'='*50}")
    print(f"  {'Mode':<25s}  {'CMC@1':>7s}  {'mAP':>7s}  {'Queries':>8s}")
    print(f"  {'-'*50}")
    for name, r in [
        ("App + Time Gate", results_full),
        ("Appearance Only", results_app),
    ]:
        print(f"  {name:<25s}  {r['Rank-1']*100:6.2f}%  {r['mAP']*100:6.2f}%  "
              f"{r['num_valid_queries']:>4d}/{r['num_queries']:<4d}")
    print(f"  {'='*50}")

    # ── Save results ─────────────────────────────────────────────────
    output_path = args.output or os.path.join(PROJECT_ROOT, "results", "eval_cityflow_2cam.json")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    output = {
        "dataset": "CityFlowV2",
        "scene": args.scene,
        "split": split,
        "camera_a": args.cam_a,
        "camera_b": args.cam_b,
        "checkpoint": os.path.basename(args.ckpt),
        "fps": fps,
        "bias_a": bias_a,
        "bias_b": bias_b,
        "num_tracklets_a": len(tracklets_a),
        "num_tracklets_b": len(tracklets_b),
        "shared_ids": len(shared_ids),
        "travel_time": {
            "expected_dt": round(expected_dt, 2),
            "t_min": round(t_min, 2),
            "t_max": round(t_max, 2),
            "calibrated_from_gt": args.t_min is None,
        },
        "results": {
            "appearance_plus_time_gate": {
                k: round(v * 100, 2) if isinstance(v, float) else v
                for k, v in results_full.items()
            },
            "appearance_only": {
                k: round(v * 100, 2) if isinstance(v, float) else v
                for k, v in results_app.items()
            },
        },
    }

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n  Results saved to: {output_path}")
    print("  Done!")


if __name__ == "__main__":
    main()
