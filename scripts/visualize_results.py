"""
Visualize Re-ID results: for each query, show top-k gallery matches
with green (correct) / red (incorrect) borders.
Caches extracted features to disk for reuse.
"""
import argparse, os, sys, re
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from clip_senet.model import CLIPSENet
from clip_senet.data.veri776 import VeRi776Eval, _parse_list
from clip_senet.evaluate import extract_features, extract_cam_from_path
import torchvision.transforms as T


def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    num_classes = ckpt["num_classes"]
    model_cfg = {k: v for k, v in cfg["model"].items() if k != "backbone"}
    model_cfg["num_classes"] = num_classes
    model_cfg["pretrained_backbone"] = False
    model = CLIPSENet(**model_cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, cfg


def get_features(model, data_root, image_size, device, cache_path):
    """Extract or load cached features."""
    if os.path.isfile(cache_path):
        print(f"Loading cached features from {cache_path}")
        data = np.load(cache_path)
        return (
            data["q_feats"], data["q_labels"], data["q_cams"], data["q_paths"],
            data["g_feats"], data["g_labels"], data["g_cams"], data["g_paths"],
        )

    sz = image_size
    eval_tf = T.Compose([
        T.Resize((sz + 32, sz + 32)),
        T.CenterCrop((sz, sz)),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    query_ds = VeRi776Eval(data_root, "query_list.txt", transform=eval_tf)
    gallery_ds = VeRi776Eval(data_root, "gallery_list.txt", transform=eval_tf)
    query_loader = DataLoader(query_ds, batch_size=32, shuffle=False, num_workers=2)
    gallery_loader = DataLoader(gallery_ds, batch_size=32, shuffle=False, num_workers=2)

    print("Extracting query features ...")
    q_feats, q_labels, q_cams = extract_features(model, query_loader, device)
    print("Extracting gallery features ...")
    g_feats, g_labels, g_cams = extract_features(model, gallery_loader, device)

    # Collect paths
    q_paths = np.array([s[0] for s in query_ds.samples])
    g_paths = np.array([s[0] for s in gallery_ds.samples])

    np.savez(cache_path,
             q_feats=q_feats, q_labels=q_labels, q_cams=q_cams, q_paths=q_paths,
             g_feats=g_feats, g_labels=g_labels, g_cams=g_cams, g_paths=g_paths)
    print(f"Saved features to {cache_path}")

    return q_feats, q_labels, q_cams, q_paths, g_feats, g_labels, g_cams, g_paths


def make_bordered_thumb(img_path, size, border, color):
    """Load image, resize, add colored border."""
    img = Image.open(img_path).convert("RGB")
    img = img.resize((size - 2 * border, size - 2 * border), Image.LANCZOS)
    bordered = Image.new("RGB", (size, size), color)
    bordered.paste(img, (border, border))
    return bordered


def draw_label(draw, x, y, text, color="white", bg="black"):
    """Draw text with background."""
    bbox = draw.textbbox((x, y), text)
    draw.rectangle([bbox[0] - 2, bbox[1] - 1, bbox[2] + 2, bbox[3] + 1], fill=bg)
    draw.text((x, y), text, fill=color)


def visualize_query(
    qi, q_feats, q_labels, q_cams, q_paths,
    g_feats, g_labels, g_cams, g_paths,
    data_root, top_k=10, thumb_size=128, border=4,
):
    """Create a single row: [query | rank1 | rank2 | ... | rankK]"""
    sim = q_feats[qi] @ g_feats.T
    order = np.argsort(-sim)

    q_id = q_labels[qi]
    q_cam = q_cams[qi]

    # Filter junk (same ID + same cam)
    g_ids_sorted = g_labels[order]
    g_cams_sorted = g_cams[order]
    g_paths_sorted = g_paths[order]
    g_sims_sorted = sim[order]

    keep = ~((g_ids_sorted == q_id) & (g_cams_sorted == q_cam))
    g_ids_clean = g_ids_sorted[keep]
    g_paths_clean = g_paths_sorted[keep]
    g_sims_clean = g_sims_sorted[keep]

    # Build row image
    n_cols = 1 + top_k
    row_w = n_cols * thumb_size + (n_cols - 1) * 4
    row_h = thumb_size + 20
    row_img = Image.new("RGB", (row_w, row_h), (40, 40, 40))
    draw = ImageDraw.Draw(row_img)

    # Query thumbnail
    q_path_full = os.path.join(data_root, str(q_paths[qi]))
    q_thumb = make_bordered_thumb(q_path_full, thumb_size, border, (255, 255, 0))  # yellow
    row_img.paste(q_thumb, (0, 0))
    draw_label(draw, 2, thumb_size + 2, f"Q: ID {q_id}", "yellow")

    # Top-K gallery matches
    for k in range(min(top_k, len(g_ids_clean))):
        gid = g_ids_clean[k]
        g_rel = str(g_paths_clean[k])
        g_path_full = os.path.join(data_root, g_rel)
        is_correct = (gid == q_id)
        color = (0, 200, 0) if is_correct else (220, 0, 0)
        x_offset = (k + 1) * (thumb_size + 4)

        g_thumb = make_bordered_thumb(g_path_full, thumb_size, border, color)
        row_img.paste(g_thumb, (x_offset, 0))

        label = f"R{k+1}: ID {gid}"
        label_color = "lime" if is_correct else "red"
        draw_label(draw, x_offset + 2, thumb_size + 2, label, label_color)

    return row_img


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", default="results/retrieval_vis.png")
    parser.add_argument("--num-queries", type=int, default=15, help="Number of queries to show")
    parser.add_argument("--top-k", type=int, default=10, help="Top-k matches per query")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--thumb-size", type=int, default=120)
    parser.add_argument("--cache", default="results/features_cache.npz")
    args = parser.parse_args()

    # Device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Device: {device}")

    # Load model
    print("Loading model ...")
    model, cfg = load_model(args.ckpt, device)

    # Ensure output dir
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(args.cache) or ".", exist_ok=True)

    # Get features
    q_feats, q_labels, q_cams, q_paths, \
    g_feats, g_labels, g_cams, g_paths = get_features(
        model, args.data, args.image_size, device, args.cache
    )

    print(f"\nQuery: {len(q_feats)}, Gallery: {len(g_feats)}")

    # Pick diverse queries: sample from different IDs
    unique_ids = np.unique(q_labels)
    np.random.seed(42)
    chosen_ids = np.random.choice(unique_ids, size=min(args.num_queries, len(unique_ids)), replace=False)
    query_indices = []
    for cid in chosen_ids:
        idxs = np.where(q_labels == cid)[0]
        query_indices.append(idxs[0])

    print(f"Visualizing {len(query_indices)} queries, top-{args.top_k} matches each ...")

    rows = []
    for qi in query_indices:
        row = visualize_query(
            qi, q_feats, q_labels, q_cams, q_paths,
            g_feats, g_labels, g_cams, g_paths,
            args.data, top_k=args.top_k, thumb_size=args.thumb_size,
        )
        rows.append(row)

    # Stack rows vertically
    total_w = max(r.width for r in rows)
    total_h = sum(r.height for r in rows) + (len(rows) - 1) * 2
    canvas = Image.new("RGB", (total_w, total_h), (30, 30, 30))

    y = 0
    for row in rows:
        canvas.paste(row, (0, y))
        y += row.height + 2

    canvas.save(args.output, quality=95)
    print(f"\nSaved visualization to {args.output}")
    print(f"  Size: {canvas.width} x {canvas.height}")


if __name__ == "__main__":
    main()
