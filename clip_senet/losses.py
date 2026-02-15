"""
Losses: Smooth Cross-Entropy (Eq. 6) + Supervised Contrastive (Eq. 7). L = L_CE + L_SupCon (Eq. 8).
Paper ref.: Section III-C, Eq. (6)-(8).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def smooth_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    smoothing: float = 0.1,
) -> torch.Tensor:
    """
    Eq. (6): L_CE with label smoothing ε.
    Paper ref.: Section III-C, Eq. (6); ε=0.1.
    """
    n_classes = logits.size(-1)
    one_hot = torch.zeros_like(logits).scatter_(1, targets.unsqueeze(1), 1.0)
    smooth_labels = one_hot * (1 - smoothing) + smoothing / n_classes
    log_probs = F.log_softmax(logits, dim=-1)
    return -(smooth_labels * log_probs).sum(dim=-1).mean()


def supervised_contrastive(
    features: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """
    Eq. (7): L_SupCon. Pull same ID together, push different IDs apart.
    features: (N, D) normalized or not; we use cosine sim via F.normalize.
    Paper ref.: Section III-C, Eq. (7).
    """
    features = F.normalize(features, p=2, dim=1)
    n = features.size(0)
    sim = torch.mm(features, features.t()) / temperature
    labels = labels.view(-1, 1)
    mask_pos = labels == labels.t()
    mask_self = torch.eye(n, device=features.device, dtype=torch.bool)
    mask_pos = mask_pos & ~mask_self
    exp_sim = torch.exp(sim)
    log_sum_exp = torch.log((exp_sim.sum(1) + 1e-8))
    pos_sim = (sim * mask_pos).sum(1)
    n_pos = mask_pos.sum(1).clamp(min=1)
    loss = -((pos_sim / n_pos) - log_sum_exp).mean()
    return loss


class CLIPSENetLoss(nn.Module):
    """L = L_CE + L_SupCon. Paper ref.: Eq. (8)."""

    def __init__(self, ce_smoothing: float = 0.1, supcon_temperature: float = 0.07):
        super().__init__()
        self.ce_smoothing = ce_smoothing
        self.supcon_temperature = supcon_temperature

    def forward(
        self,
        logits: torch.Tensor,
        features: torch.Tensor,
        targets: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        l_ce = smooth_cross_entropy(logits, targets, self.ce_smoothing)
        l_sup = supervised_contrastive(features, targets, self.supcon_temperature)
        return l_ce + l_sup, l_ce, l_sup
