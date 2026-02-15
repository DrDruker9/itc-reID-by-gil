"""
Local evaluation: load checkpoint, extract query/gallery features, compute mAP + CMC.
Saves results to JSON and top-k retrieval crops per query to disk.

Usage:
  python scripts/eval_local.py --ckpt <path> --data <DATA_ROOT> --rerank --save-crops
"""
import argparse
import json
import sys
import os
import shutil

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torchvision.transforms as T
from torch.utils.data import DataLoader
from PIL import Image

from clip_senet.model import CLIPSENet
from clip_senet.data.veri776 import VeRi776Eval, _parse_list
from clip_senet.evaluate import extract_features, evaluate, evaluate_with_rerank


# ═══════════════════════════════════════════════════════════════════
# Retrieval visualisation helpers
# ═══════════════════════════════════════════════════════════════════

def save_retrieval_crops(
    q_feats, g_feats, q_labels, g_labels, q_cams, g_cams,
    q_paths, g_paths, data_root, output_dir,
    top_k: int = 10, num_queries: int = 50,
    dist_matrix=None,
):
    """
    For *num_queries* random queries, save:
      - the query image
      - the top-k gallery retrievals (green border = correct, red = wrong)
    Also writes a retrieval_results.json with per-query records.
    """
    os.makedirs(output_dir, exist_ok=True)
    n_q = q_feats.shape[0]
    rng = np.random.default_rng(42)
    indices = rng.choice(n_q, size=min(num_queries, n_q), replace=False)
    indices.sort()

    # Similarity / distance matrix
    if dist_matrix is not None:
        # lower = better (re-ranked distance)
        use_dist = True
        mat = dist_matrix
    else:
        # higher = better (cosine sim)
        use_dist = False
        mat = q_feats @ g_feats.T

    records = []
    for rank_i, qi in enumerate(indices):
        q_id = int(q_labels[qi])
        q_cam = int(q_cams[qi])
        q_rel = q_paths[qi]  # relative path like "image_query/0002_c005_..."

        # Sort gallery
        if use_dist:
            order = np.argsort(mat[qi])
        else:
            order = np.argsort(-mat[qi])

        g_ids_sorted = g_labels[order]
        g_cams_sorted = g_cams[order]
        g_paths_sorted = [g_paths[j] for j in order]

        # Remove junk (same ID + same camera)
        keep = ~((g_ids_sorted == q_id) & (g_cams_sorted == q_cam))
        g_ids_clean = g_ids_sorted[keep]
        g_paths_clean = [p for p, k in zip(g_paths_sorted, keep) if k]

        # Query folder
        q_dir = os.path.join(output_dir, f"query_{rank_i:03d}_id{q_id}")
        os.makedirs(q_dir, exist_ok=True)

        # Copy query image
        q_src = os.path.join(data_root, q_rel)
        q_dst = os.path.join(q_dir, f"query_{os.path.basename(q_rel)}")
        if os.path.isfile(q_src):
            shutil.copy2(q_src, q_dst)

        # Top-k gallery retrievals
        retrievals = []
        for k in range(min(top_k, len(g_ids_clean))):
            g_id = int(g_ids_clean[k])
            correct = g_id == q_id
            g_rel = g_paths_clean[k]
            g_src = os.path.join(data_root, g_rel)
            tag = "correct" if correct else "wrong"
            g_dst = os.path.join(q_dir, f"rank{k+1:02d}_{tag}_{os.path.basename(g_rel)}")
            if os.path.isfile(g_src):
                shutil.copy2(g_src, g_dst)
            retrievals.append({
                "rank": k + 1,
                "gallery_id": g_id,
                "correct": correct,
                "filename": os.path.basename(g_rel),
            })

        records.append({
            "query_index": int(qi),
            "query_id": q_id,
            "query_cam": q_cam,
            "query_file": os.path.basename(q_rel),
            "folder": os.path.basename(q_dir),
            "retrievals": retrievals,
        })

    # Save JSON summary
    json_path = os.path.join(output_dir, "retrieval_results.json")
    with open(json_path, "w") as f:
        json.dump({"num_queries": len(records), "queries": records}, f, indent=2)
    print(f"  Saved {len(records)} retrieval visualisations to {output_dir}")
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True, help="Path to .pth checkpoint")
    parser.add_argument("--data", required=True, help="VeRi DATA_ROOT with list files")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"),
                        help="Device: auto | cpu | cuda | mps (default: auto)")
    parser.add_argument("--image-size", type=int, default=320, help="Image size (default 320)")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--rerank", action="store_true", help="Apply k-reciprocal re-ranking")
    parser.add_argument("--k1", type=int, default=20, help="Re-rank k1 (default: 20)")
    parser.add_argument("--k2", type=int, default=6, help="Re-rank k2 (default: 6)")
    parser.add_argument("--lambda-value", type=float, default=0.3, help="Re-rank lambda (default: 0.3)")
    parser.add_argument("--save-crops", action="store_true", help="Save retrieval crops to results/")
    parser.add_argument("--num-vis", type=int, default=50, help="Number of queries to visualise")
    parser.add_argument("--top-k", type=int, default=10, help="Top-K retrievals to save per query")
    parser.add_argument("--output-dir", default=None, help="Output directory (default: results/eval_crops)")
    args = parser.parse_args()

    if args.device != "auto":
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Device: {device}")

    # ── Output directory ─────────────────────────────────────────────
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results_dir = os.path.join(project_root, "results")
    os.makedirs(results_dir, exist_ok=True)
    crop_dir = args.output_dir or os.path.join(results_dir, "eval_crops")

    # ── Load checkpoint ──────────────────────────────────────────────
    print(f"\nLoading checkpoint: {args.ckpt}")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    num_classes = ckpt["num_classes"]
    epochs_trained = ckpt.get("epoch", "?")
    print(f"  Trained for {epochs_trained} epochs, {num_classes} classes")

    # ── Build model (auto-detect IBN vs plain BN from state_dict) ───
    state_dict = ckpt["model_state_dict"]
    has_ibn = any("bn1.IN.weight" in k for k in state_dict.keys())
    print(f"  Backbone type: {'IBN-a' if has_ibn else 'plain BN'}")

    model_cfg = {k: v for k, v in cfg["model"].items() if k != "backbone"}
    model_cfg["num_classes"] = num_classes
    model_cfg["pretrained_backbone"] = False  # don't need ImageNet weights
    model_cfg["use_ibn"] = has_ibn
    model = CLIPSENet(**model_cfg).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"  Model loaded: {n_params:.1f}M params")

    # ── Data loaders ─────────────────────────────────────────────────
    sz = args.image_size
    eval_tf = T.Compose([
        T.Resize((sz + 32, sz + 32)),
        T.CenterCrop((sz, sz)),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    q_pairs = _parse_list(args.data, "query_list.txt")
    g_pairs = _parse_list(args.data, "gallery_list.txt")
    print(f"\n  Query  : {len(q_pairs)} images")
    print(f"  Gallery: {len(g_pairs)} images")

    if not q_pairs or not g_pairs:
        print("ERROR: query_list.txt or gallery_list.txt not found / empty!")
        return

    query_ds = VeRi776Eval(args.data, "query_list.txt", transform=eval_tf)
    gallery_ds = VeRi776Eval(args.data, "gallery_list.txt", transform=eval_tf)

    query_loader = DataLoader(
        query_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )
    gallery_loader = DataLoader(
        gallery_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )

    # Keep paths for crop saving
    q_rel_paths = [p for p, _ in q_pairs]
    g_rel_paths = [p for p, _ in g_pairs]

    # ── Extract features ─────────────────────────────────────────────
    print("\nExtracting features ...")
    q_feats, q_labels, q_cams = extract_features(model, query_loader, device)
    g_feats, g_labels, g_cams = extract_features(model, gallery_loader, device)
    print(f"  Query features : {q_feats.shape}")
    print(f"  Gallery features: {g_feats.shape}")

    # ── Evaluate (no re-rank) ────────────────────────────────────────
    print("\nComputing mAP and CMC ...")
    results = evaluate(q_feats, g_feats, q_labels, g_labels, q_cams, g_cams)

    print(f"\n{'='*50}")
    print(f"  VeRi-776 Evaluation Results")
    print(f"{'='*50}")
    print(f"  mAP    : {results['mAP']*100:.2f}%")
    print(f"  Rank-1 : {results['Rank-1']*100:.2f}%")
    print(f"  Rank-5 : {results['Rank-5']*100:.2f}%")
    print(f"  Rank-10: {results['Rank-10']*100:.2f}%")
    print(f"  Queries: {results['num_valid_queries']}/{results['num_queries']}")
    print(f"{'='*50}")
    print(f"\n  Paper (CLIP-SENet, no re-rank): mAP=84.8%  R1=97.4%")
    print(f"  Paper (CLIP-SENet, re-rank)   : mAP=92.9%  R1=98.7%")

    # Build output JSON
    output_json = {
        "dataset": "VeRi-776",
        "checkpoint": os.path.basename(args.ckpt),
        "epochs_trained": epochs_trained,
        "num_classes": int(num_classes),
        "num_queries": int(q_feats.shape[0]),
        "num_gallery": int(g_feats.shape[0]),
        "image_size": [sz, sz],
        "backbone": "ResNeXt101-IBN-a" if has_ibn else "ResNeXt101",
        "device": str(device),
        "results_no_rerank": {
            "mAP": round(results["mAP"] * 100, 2),
            "Rank-1": round(results["Rank-1"] * 100, 2),
            "Rank-5": round(results["Rank-5"] * 100, 2),
            "Rank-10": round(results["Rank-10"] * 100, 2),
        },
        "paper_reference": {
            "mAP_no_rerank": 84.8,
            "Rank-1_no_rerank": 97.4,
            "mAP_rerank": 92.9,
            "Rank-1_rerank": 98.7,
        },
    }

    rr_dist_matrix = None

    # ── Re-ranking (optional) ────────────────────────────────────────
    if args.rerank:
        print(f"\n{'='*50}")
        print("  Applying k-reciprocal re-ranking ...")
        print(f"{'='*50}")
        rr_results = evaluate_with_rerank(
            q_feats, g_feats, q_labels, g_labels, q_cams, g_cams,
            k1=args.k1, k2=args.k2, lambda_value=args.lambda_value,
        )
        print(f"\n{'='*50}")
        print(f"  VeRi-776 Results (with re-ranking)")
        print(f"{'='*50}")
        print(f"  mAP    : {rr_results['mAP']*100:.2f}%")
        print(f"  Rank-1 : {rr_results['Rank-1']*100:.2f}%")
        print(f"  Rank-5 : {rr_results['Rank-5']*100:.2f}%")
        print(f"  Rank-10: {rr_results['Rank-10']*100:.2f}%")
        print(f"  k1={rr_results['k1']}, k2={rr_results['k2']}, lambda={rr_results['lambda']}")
        print(f"{'='*50}")

        output_json["results_rerank"] = {
            "mAP": round(rr_results["mAP"] * 100, 2),
            "Rank-1": round(rr_results["Rank-1"] * 100, 2),
            "Rank-5": round(rr_results["Rank-5"] * 100, 2),
            "Rank-10": round(rr_results["Rank-10"] * 100, 2),
            "k1": rr_results["k1"],
            "k2": rr_results["k2"],
            "lambda": rr_results["lambda"],
        }

        # Re-compute distance matrix for crop saving (re-ranked)
        from clip_senet.evaluate import re_rank as _re_rank
        print("\n  Re-computing distance matrix for retrieval crops ...")
        rr_dist_matrix = _re_rank(q_feats, g_feats, args.k1, args.k2, args.lambda_value)

    # ── Save results JSON ────────────────────────────────────────────
    json_path = os.path.join(results_dir, "eval_veri776.json")
    with open(json_path, "w") as f:
        json.dump(output_json, f, indent=2)
    print(f"\n  Results saved to: {json_path}")

    # ── Save retrieval crops ─────────────────────────────────────────
    if args.save_crops:
        print(f"\n{'='*50}")
        print(f"  Saving retrieval crops ...")
        print(f"{'='*50}")
        save_retrieval_crops(
            q_feats, g_feats, q_labels, g_labels, q_cams, g_cams,
            q_rel_paths, g_rel_paths, args.data, crop_dir,
            top_k=args.top_k, num_queries=args.num_vis,
            dist_matrix=rr_dist_matrix,
        )

    print(f"\n  All done!")


if __name__ == "__main__":
    main()
