"""
Evaluation: feature extraction, mAP, CMC (Rank-1/5/10), k-reciprocal re-ranking.
Standard Re-ID protocol: for each query, rank gallery by cosine distance,
exclude same-ID + same-camera matches ("junk"), compute AP.
Paper ref.: Section IV-B "Evaluation".
"""
import re
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm


def extract_cam_from_path(path: str) -> int:
    """Extract camera ID from VeRi filename: 0002_c005_00030600_0.jpg -> 5"""
    fname = path.split("/")[-1]
    m = re.search(r"_c(\d+)", fname)
    return int(m.group(1)) if m else -1


@torch.no_grad()
def extract_features(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract L2-normalised embeddings from the model.
    Returns (features, labels, cam_ids) as numpy arrays.
    """
    model.eval()
    all_feats, all_labels, all_cams = [], [], []

    for images, labels, paths in tqdm(loader, desc="Extracting features"):
        images = images.to(device, non_blocking=True)
        _, feats = model(images, return_feats=True)
        feats = F.normalize(feats, p=2, dim=1)
        all_feats.append(feats.cpu().numpy())
        all_labels.append(labels.numpy() if isinstance(labels, torch.Tensor) else np.array(labels))
        cams = np.array([extract_cam_from_path(p) for p in paths])
        all_cams.append(cams)

    return (
        np.concatenate(all_feats, axis=0),
        np.concatenate(all_labels, axis=0),
        np.concatenate(all_cams, axis=0),
    )


def compute_ap(
    index: np.ndarray,
    good_index: np.ndarray,
) -> float:
    """Compute Average Precision for one query."""
    n_good = len(good_index)
    if n_good == 0:
        return 0.0
    mask = np.isin(index, good_index)
    rows_good = np.where(mask)[0]
    n_good = len(rows_good)
    if n_good == 0:
        return 0.0
    cum_good = np.arange(1, n_good + 1, dtype=np.float64)
    precision_at_k = cum_good / (rows_good + 1.0)
    return float(np.sum(precision_at_k) / n_good)


def evaluate(
    q_feats: np.ndarray,
    g_feats: np.ndarray,
    q_labels: np.ndarray,
    g_labels: np.ndarray,
    q_cams: np.ndarray,
    g_cams: np.ndarray,
    max_rank: int = 10,
) -> dict:
    """
    Standard Re-ID evaluation: mAP + CMC.
    For each query, exclude gallery images with same ID AND same camera.
    """
    n_query = q_feats.shape[0]

    # Cosine similarity -> distance (feats are already L2-normalised)
    sim = q_feats @ g_feats.T  # (n_query, n_gallery)

    all_ap = []
    cmc = np.zeros(max_rank, dtype=np.float64)

    for i in range(n_query):
        q_id = q_labels[i]
        q_cam = q_cams[i]

        # Sort gallery by descending similarity
        order = np.argsort(-sim[i])
        g_ids_sorted = g_labels[order]
        g_cams_sorted = g_cams[order]

        # Remove junk: same ID AND same camera
        junk_mask = (g_ids_sorted == q_id) & (g_cams_sorted == q_cam)
        keep = ~junk_mask
        g_ids_clean = g_ids_sorted[keep]

        # Good matches: same ID (different camera)
        good_mask = g_ids_clean == q_id
        good_indices = np.where(good_mask)[0]

        if len(good_indices) == 0:
            continue

        # AP
        ap = compute_ap(np.arange(len(g_ids_clean)), good_indices)
        all_ap.append(ap)

        # CMC: first correct match
        first_hit = good_indices[0]
        if first_hit < max_rank:
            cmc[first_hit:] += 1

    mAP = float(np.mean(all_ap)) if all_ap else 0.0
    cmc = cmc / n_query

    return {
        "mAP": mAP,
        "Rank-1": float(cmc[0]) if max_rank >= 1 else 0.0,
        "Rank-5": float(cmc[4]) if max_rank >= 5 else 0.0,
        "Rank-10": float(cmc[9]) if max_rank >= 10 else 0.0,
        "num_queries": n_query,
        "num_valid_queries": len(all_ap),
    }


# ═══════════════════════════════════════════════════════════════════
# K-reciprocal Re-ranking (Zhong et al., CVPR 2017)
# Paper ref.: Section IV-B; params k1=20, k2=6, lambda=0.3
# ═══════════════════════════════════════════════════════════════════

def _k_reciprocal_neighbors(initial_rank: np.ndarray, i: int, k: int) -> np.ndarray:
    """Get k-reciprocal nearest neighbors of probe i."""
    forward_k = initial_rank[i, :k + 1]
    backward_k = set()
    for candidate in forward_k:
        if i in initial_rank[candidate, :k + 1]:
            backward_k.add(candidate)
    return np.array(list(backward_k), dtype=np.int32)


def re_rank(
    q_feats: np.ndarray,
    g_feats: np.ndarray,
    k1: int = 20,
    k2: int = 6,
    lambda_value: float = 0.3,
) -> np.ndarray:
    """
    K-reciprocal re-ranking.
    Returns re-ranked distance matrix (n_query, n_gallery).

    Combines original distance with Jaccard distance on k-reciprocal neighbor sets.
    """
    print(f"[Re-rank] k1={k1}, k2={k2}, lambda={lambda_value}")
    n_q = q_feats.shape[0]
    n_g = g_feats.shape[0]
    n_all = n_q + n_g

    # Concatenate query and gallery features
    all_feats = np.concatenate([q_feats, g_feats], axis=0)  # (n_all, D)

    # Pairwise Euclidean distance (on L2-normalised features, this = 2 - 2*cosine)
    print("[Re-rank] Computing pairwise distances ...")
    dist = 2.0 - 2.0 * (all_feats @ all_feats.T)  # (n_all, n_all)
    np.clip(dist, 0, None, out=dist)

    # Initial ranking by distance (ascending)
    initial_rank = np.argsort(dist, axis=1)

    # Build k-reciprocal neighbor sets and compute V (Jaccard encoding)
    print("[Re-rank] Building k-reciprocal sets ...")
    V = np.zeros((n_all, n_all), dtype=np.float32)

    for i in tqdm(range(n_all), desc="[Re-rank] Encoding", ncols=80):
        # k-reciprocal neighbors
        k_reciprocal = _k_reciprocal_neighbors(initial_rank, i, k1)

        # Expand with 1/2 * k1 reciprocal neighbors of each neighbor
        expanded = set(k_reciprocal.tolist())
        for kr in k_reciprocal:
            kr_recip = _k_reciprocal_neighbors(initial_rank, kr, int(np.round(k1 / 2)))
            # Add if at least 2/3 overlap with original set
            if len(set(kr_recip.tolist()) & expanded) >= 2 / 3 * len(kr_recip):
                expanded.update(kr_recip.tolist())

        expanded = np.array(list(expanded), dtype=np.int32)

        # Gaussian kernel weighting
        weight = np.exp(-dist[i, expanded] / np.maximum(dist[i, expanded[0]], 1e-8))
        V[i, expanded] = weight / (np.sum(weight) + 1e-8)

    # Local query expansion with k2 neighbors
    if k2 > 0:
        print("[Re-rank] Local query expansion ...")
        V_qe = np.zeros_like(V)
        for i in range(n_all):
            neighbors = initial_rank[i, :k2]
            V_qe[i] = np.mean(V[neighbors], axis=0)
        V = V_qe

    # Jaccard distance
    print("[Re-rank] Computing Jaccard distance ...")
    # Only compute query-to-gallery block
    jaccard_dist = np.zeros((n_q, n_g), dtype=np.float32)
    for i in tqdm(range(n_q), desc="[Re-rank] Jaccard", ncols=80):
        # Min of V[i] and V[n_q + j] for each gallery j
        q_v = V[i]
        for j in range(n_g):
            g_v = V[n_q + j]
            minimum = np.minimum(q_v, g_v)
            jaccard_dist[i, j] = 1.0 - np.sum(minimum) / (np.sum(np.maximum(q_v, g_v)) + 1e-8)

    # Original distance (query-to-gallery)
    orig_dist = dist[:n_q, n_q:]

    # Final combined distance
    final_dist = lambda_value * orig_dist + (1 - lambda_value) * jaccard_dist
    print("[Re-rank] Done.")
    return final_dist


def evaluate_with_rerank(
    q_feats: np.ndarray,
    g_feats: np.ndarray,
    q_labels: np.ndarray,
    g_labels: np.ndarray,
    q_cams: np.ndarray,
    g_cams: np.ndarray,
    k1: int = 20,
    k2: int = 6,
    lambda_value: float = 0.3,
    max_rank: int = 10,
) -> dict:
    """Evaluate with k-reciprocal re-ranking."""
    final_dist = re_rank(q_feats, g_feats, k1, k2, lambda_value)

    n_query = q_feats.shape[0]
    all_ap = []
    cmc = np.zeros(max_rank, dtype=np.float64)

    for i in range(n_query):
        q_id = q_labels[i]
        q_cam = q_cams[i]

        # Sort gallery by ascending distance (lower = better)
        order = np.argsort(final_dist[i])
        g_ids_sorted = g_labels[order]
        g_cams_sorted = g_cams[order]

        # Remove junk: same ID AND same camera
        junk_mask = (g_ids_sorted == q_id) & (g_cams_sorted == q_cam)
        keep = ~junk_mask
        g_ids_clean = g_ids_sorted[keep]

        good_mask = g_ids_clean == q_id
        good_indices = np.where(good_mask)[0]

        if len(good_indices) == 0:
            continue

        ap = compute_ap(np.arange(len(g_ids_clean)), good_indices)
        all_ap.append(ap)

        first_hit = good_indices[0]
        if first_hit < max_rank:
            cmc[first_hit:] += 1

    mAP = float(np.mean(all_ap)) if all_ap else 0.0
    cmc = cmc / n_query

    return {
        "mAP": mAP,
        "Rank-1": float(cmc[0]) if max_rank >= 1 else 0.0,
        "Rank-5": float(cmc[4]) if max_rank >= 5 else 0.0,
        "Rank-10": float(cmc[9]) if max_rank >= 10 else 0.0,
        "num_queries": n_query,
        "num_valid_queries": len(all_ap),
        "rerank": True,
        "k1": k1,
        "k2": k2,
        "lambda": lambda_value,
    }
