"""
CLIP-SENet feature extraction wrapper.
Loads the trained checkpoint and extracts L2-normalised 2048-d embeddings
from vehicle crop images.
"""
import sys
import os
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image

# Ensure clip_senet package is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from clip_senet.model import CLIPSENet


def _resolve_device(device_str: str) -> torch.device:
    """Resolve 'auto' to the best available device."""
    if device_str == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_str)


class FeatureExtractor:
    """
    Wraps CLIP-SENet for per-crop feature extraction.
    Loads checkpoint once; call extract() with BGR crops.
    """

    def __init__(
        self,
        checkpoint_path: str,
        image_size: int = 224,
        device: str = "auto",
        half: bool = False,
    ):
        self.device = _resolve_device(device)
        self.image_size = image_size
        # Enable FP16 only on CUDA/MPS (CPU does not benefit)
        self.use_half = half and self.device.type in ("cuda", "mps")

        # Load checkpoint
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        cfg = ckpt["config"]
        num_classes = ckpt["num_classes"]

        # Auto-detect IBN vs plain backbone from state_dict keys
        state_dict = ckpt["model_state_dict"]
        has_ibn = any("bn1.IN.weight" in k for k in state_dict.keys())
        print(f"[FeatureExtractor] Checkpoint backbone: {'IBN-a' if has_ibn else 'plain BN'}")

        # Build model matching the checkpoint architecture
        model_cfg = {k: v for k, v in cfg["model"].items() if k != "backbone"}
        model_cfg["num_classes"] = num_classes
        model_cfg["pretrained_backbone"] = False
        model_cfg["use_ibn"] = has_ibn
        self.model = CLIPSENet(**model_cfg).to(self.device)
        self.model.load_state_dict(state_dict)
        self.model.eval()

        if self.use_half:
            self.model.half()

        # Transform: same as eval in training
        self.transform = T.Compose([
            T.Resize((image_size + 32, image_size + 32)),
            T.CenterCrop((image_size, image_size)),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

        precision = "FP16" if self.use_half else "FP32"
        print(f"[FeatureExtractor] Loaded on {self.device} ({precision}), "
              f"{sum(p.numel() for p in self.model.parameters())/1e6:.1f}M params")

    @torch.no_grad()
    def extract(self, crop_bgr: np.ndarray) -> np.ndarray:
        """
        Extract a single L2-normalised feature vector from a BGR crop.
        Returns numpy array of shape (2048,).
        """
        # BGR -> RGB -> PIL -> tensor
        rgb = crop_bgr[:, :, ::-1]
        pil_img = Image.fromarray(rgb)
        tensor = self.transform(pil_img).unsqueeze(0).to(self.device)
        if self.use_half:
            tensor = tensor.half()

        _, feats = self.model(tensor, return_feats=True)
        feats = F.normalize(feats.float(), p=2, dim=1)
        return feats[0].cpu().numpy()

    @torch.no_grad()
    def extract_batch(self, crops_bgr: list[np.ndarray]) -> np.ndarray:
        """
        Extract features for a batch of BGR crops.
        Returns numpy array of shape (N, 2048).
        """
        if len(crops_bgr) == 0:
            return np.empty((0, 2048), dtype=np.float32)

        tensors = []
        for crop in crops_bgr:
            rgb = crop[:, :, ::-1]
            pil_img = Image.fromarray(rgb)
            tensors.append(self.transform(pil_img))

        batch = torch.stack(tensors).to(self.device)
        if self.use_half:
            batch = batch.half()
        _, feats = self.model(batch, return_feats=True)
        feats = F.normalize(feats.float(), p=2, dim=1)
        return feats.cpu().numpy()
