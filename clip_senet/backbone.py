"""
CNN Backbone: ResNeXt101-IBN-a + GAP.
Paper ref.: Section III-A, Eq. (1): T^a = GAP(f_backbone([X]_N; θ)) ∈ R^{N×D}
IBN-a: Pan et al., ECCV 2018 — Instance + Batch Norm in early stages for domain
generalisation, standard in vehicle/person Re-ID.
"""
import torch
import torch.nn as nn
from torchvision.models import resnext101_32x8d, ResNeXt101_32X8D_Weights
from torchvision.models.resnet import ResNet


# ═══════════════════════════════════════════════════════════════════
# IBN-a Module (Pan et al., ECCV 2018)
# ═══════════════════════════════════════════════════════════════════

class IBN(nn.Module):
    """
    Instance-Batch Normalisation (IBN-a).
    Split channels in half: first half → InstanceNorm, second half → BatchNorm.
    """

    def __init__(self, planes: int):
        super().__init__()
        half = planes // 2
        self.half = half
        self.IN = nn.InstanceNorm2d(half, affine=True)
        self.BN = nn.BatchNorm2d(planes - half)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        split = torch.split(x, [self.half, x.size(1) - self.half], dim=1)
        out1 = self.IN(split[0].contiguous())
        out2 = self.BN(split[1].contiguous())
        return torch.cat([out1, out2], dim=1)


def _apply_ibn_a(model: nn.Module) -> nn.Module:
    """
    Retrofit IBN-a into an existing ResNet/ResNeXt:
    Replace the *first* BN in each Bottleneck block of layer1, layer2, layer3
    with an IBN module (InstanceNorm + BatchNorm split).

    Layer4 is left untouched (standard IBN-a design — keeping pure BN in the
    last stage preserves discriminative features).
    """
    for layer_name in ["layer1", "layer2", "layer3"]:
        layer = getattr(model, layer_name, None)
        if layer is None:
            continue
        for block in layer:
            # Bottleneck: bn1 is after the first 1x1 conv
            if hasattr(block, "bn1"):
                planes = block.bn1.num_features
                block.bn1 = IBN(planes)
    return model


def build_resnext101_ibn(pretrained: bool = True, num_classes: int = 0) -> nn.Module:
    """
    ResNeXt101-IBN-a without final FC; add GAP. Output dim D=2048.
    Loads ImageNet-pretrained weights first, then retrofits IBN-a layers.
    BN weights are partially reused; IN layers start from default init.
    """
    weights = ResNeXt101_32X8D_Weights.IMAGENET1K_V2 if pretrained else None
    model = resnext101_32x8d(weights=weights)

    # Retrofit IBN-a into early stages
    model = _apply_ibn_a(model)

    if isinstance(model, ResNet):
        model.fc = nn.Identity()
    else:
        model.fc = nn.Identity()
    return model


def build_resnext101_plain(pretrained: bool = True) -> nn.Module:
    """ResNeXt101 WITHOUT IBN — for loading legacy checkpoints."""
    weights = ResNeXt101_32X8D_Weights.IMAGENET1K_V2 if pretrained else None
    model = resnext101_32x8d(weights=weights)
    model.fc = nn.Identity()
    return model


class Backbone(nn.Module):
    """Backbone + GAP. ResNet/ResNeXt already use avgpool before fc; fc=Identity gives (N, 2048)."""

    def __init__(self, pretrained: bool = True, use_ibn: bool = True):
        super().__init__()
        if use_ibn:
            self.backbone = build_resnext101_ibn(pretrained=pretrained)
        else:
            self.backbone = build_resnext101_plain(pretrained=pretrained)
        self.out_dim = 2048

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)
