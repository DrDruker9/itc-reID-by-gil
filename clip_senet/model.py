"""
CLIP-SENet full model: Backbone + SEM + AFEM + final T = T^u + T^s'.
Paper ref.: Section III, Eq. (1)-(5); Fig. 2.
"""
import torch
import torch.nn as nn
from .backbone import Backbone
from .sem import SEM
from .afem import AFEM


class CLIPSENet(nn.Module):
    """
    T^a = Backbone(X); T^s, T^u = SEM(X, T^a); T^s' = AFEM(T^s); T = T^u + T^s'; logits = classifier(T).
    Paper ref.: Fig. 2; Eq. (5).
    """

    def __init__(
        self,
        num_classes: int,
        backbone_dim: int = 2048,
        semantic_dim: int = 512,
        fusion_dim: int = 2048,
        num_groups: int = 32,
        pretrained_backbone: bool = True,
        use_ibn: bool = True,
    ):
        super().__init__()
        self.backbone = Backbone(pretrained=pretrained_backbone, use_ibn=use_ibn)
        self.sem = SEM(
            semantic_dim=semantic_dim,
            appearance_dim=backbone_dim,
            fusion_dim=fusion_dim,
        )
        self.afem = AFEM(in_dim=semantic_dim, num_groups=num_groups)
        self.proj_s = nn.Linear(semantic_dim, fusion_dim) if semantic_dim != fusion_dim else nn.Identity()
        self.classifier = nn.Linear(fusion_dim, num_classes)
        self.fusion_dim = fusion_dim

    def forward(
        self,
        x: torch.Tensor,
        return_feats: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        t_a = self.backbone(x)
        t_s, t_u = self.sem(x, t_a)
        t_s_prime = self.afem(t_s)
        if hasattr(self.proj_s, "weight"):
            t_s_prime = self.proj_s(t_s_prime)
        t = t_u + t_s_prime
        logits = self.classifier(t)
        if return_feats:
            return logits, t
        return logits
