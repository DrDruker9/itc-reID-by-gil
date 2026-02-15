"""
Semantic Extraction Module (SEM).
Paper ref.: Section III-B, Eq. (2) T^s = I([X]_N; ε), Eq. (3) T^u = FC[T^s ⊕ T^a]
Uses CLIP/TinyCLIP image encoder only (no text). Fusion: concat T^s and T^a then FC to 2048.
"""
import torch
import torch.nn as nn
from typing import Optional

try:
    import open_clip
    _OPEN_CLIP = True
except ImportError:
    _OPEN_CLIP = False


def build_clip_image_encoder(arch: str = "ViT-B-32", pretrained: str = "openai") -> nn.Module:
    """
    CLIP or TinyCLIP image encoder. Paper uses TinyCLIP ViT-B/32.
    Fallback: use open_clip ViT-B/32 (same patch size). For TinyCLIP load from wkcn/TinyCLIP.
    """
    if not _OPEN_CLIP:
        # Fallback: simple projection so training runs without open_clip
        return None
    model, _, _ = open_clip.create_model_and_transforms(arch, pretrained=pretrained)
    return model.visual


class SEM(nn.Module):
    """SEM: image encoder -> T^s; then T^u = FC(T^s || T^a). Paper ref.: Eq. (2), (3)."""

    def __init__(
        self,
        semantic_dim: int = 512,
        appearance_dim: int = 2048,
        fusion_dim: int = 2048,
        use_open_clip: bool = True,
    ):
        super().__init__()
        self.semantic_dim = semantic_dim
        self.appearance_dim = appearance_dim
        self.fusion_dim = fusion_dim
        if use_open_clip and _OPEN_CLIP:
            self.encoder = build_clip_image_encoder()
            if self.encoder is not None:
                self._encoder_out_dim = getattr(self.encoder, "output_dim", 512)
            else:
                self._encoder_out_dim = semantic_dim
                self.encoder = nn.Linear(appearance_dim, semantic_dim)
        else:
            self._encoder_out_dim = semantic_dim
            self.encoder = nn.Linear(appearance_dim, semantic_dim)
        # Paper Section III-B: "pre-trained parameters are fixed" — freeze CLIP encoder
        if use_open_clip and _OPEN_CLIP and not isinstance(self.encoder, nn.Linear):
            for p in self.encoder.parameters():
                p.requires_grad = False

        self.proj_semantic = nn.Linear(self._encoder_out_dim, semantic_dim) if self._encoder_out_dim != semantic_dim else nn.Identity()
        self.fusion = nn.Linear(semantic_dim + appearance_dim, fusion_dim)

    def forward(self, x: torch.Tensor, t_a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        x: (N, 3, H, W) input images (for encoder).
        t_a: (N, 2048) appearance from backbone.
        Returns (T^s, T^u). T^s for AFEM; T^u fused.
        """
        if hasattr(self.encoder, "forward") and not isinstance(self.encoder, nn.Linear):
            # CLIP ViT-B/32 expects 224x224; resize if needed
            clip_input = x
            if x.shape[-1] != 224 or x.shape[-2] != 224:
                clip_input = nn.functional.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
            # Frozen encoder: run with no_grad to avoid storing activation
            # graphs. This saves ~2-3 GB VRAM. Output is detached so
            # downstream gradients flow through proj_semantic / fusion only.
            with torch.no_grad():
                t_s = self.encoder(clip_input)
                if isinstance(t_s, tuple):
                    t_s = t_s[0]
            t_s = t_s.detach()  # ensure no grad graph leaks
        else:
            t_s = self.encoder(t_a if t_a.dim() == 2 else t_a.flatten(1))
        t_s = self.proj_semantic(t_s)
        fused = torch.cat([t_s, t_a], dim=1)
        t_u = self.fusion(fused)
        return t_s, t_u
