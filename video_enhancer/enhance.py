#!/usr/bin/env python3
"""
Video enhancer using Real-ESRGAN.
Upscales + denoises traffic camera footage frame-by-frame.
Self-contained RRDB architecture — no basicsr dependency needed.

Usage:
    python video_enhancer/enhance.py --input videos/ --output videos/enhanced/
    python video_enhancer/enhance.py --input videos/DEK-CCTV-0037.mp4 --device mps
"""
import argparse
import os
import sys
import glob
import time
import math

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.hub import download_url_to_file, get_dir
from tqdm import tqdm


# ============================= RRDB Architecture =============================
# Residual-in-Residual Dense Block network (same as Real-ESRGAN uses)
# Implemented standalone to avoid basicsr/Python 3.13 compatibility issues.

class ResidualDenseBlock(nn.Module):
    def __init__(self, num_feat=64, num_grow_ch=32):
        super().__init__()
        self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(nn.Module):
    def __init__(self, num_feat, num_grow_ch=32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, x):
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        return out * 0.2 + x


class RRDBNet(nn.Module):
    def __init__(self, num_in_ch=3, num_out_ch=3, scale=4,
                 num_feat=64, num_block=23, num_grow_ch=32):
        super().__init__()
        self.scale = scale
        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB(num_feat, num_grow_ch) for _ in range(num_block)])
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        # Upsampling
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        feat = self.conv_first(x)
        body_feat = self.conv_body(self.body(feat))
        feat = feat + body_feat
        # 4x upsampling (2x + 2x)
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode='nearest')))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode='nearest')))
        out = self.conv_last(self.lrelu(self.conv_hr(feat)))
        return out


# ============================= Upsampler =====================================

MODEL_URLS = {
    "RealESRGAN_x4plus": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
    "RealESRGAN_x2plus": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
}

MODEL_CONFIGS = {
    "RealESRGAN_x4plus": dict(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4),
    "RealESRGAN_x2plus": dict(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=2),
}


def _download_model(model_name: str) -> str:
    """Download model weights if not cached. Returns path to .pth file."""
    hub_dir = get_dir()
    model_dir = os.path.join(hub_dir, "realesrgan")
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, f"{model_name}.pth")
    if not os.path.isfile(model_path):
        url = MODEL_URLS[model_name]
        print(f"[Enhancer] Downloading {model_name} ...")
        download_url_to_file(url, model_path)
    return model_path


class Upsampler:
    """Real-ESRGAN upsampler with MPS/CUDA/CPU support and optional tiling."""

    def __init__(
        self,
        model_name: str = "RealESRGAN_x4plus",
        device: str = "auto",
        tile_size: int = 0,
        tile_pad: int = 10,
    ):
        # Resolve device
        if device == "auto":
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        self.tile_size = tile_size
        self.tile_pad = tile_pad

        # Build and load model
        cfg = MODEL_CONFIGS[model_name]
        self.scale = cfg["scale"]
        self.model = RRDBNet(**cfg)

        model_path = _download_model(model_name)
        state = torch.load(model_path, map_location="cpu", weights_only=True)
        # Some checkpoints wrap in 'params_ema' or 'params'
        if "params_ema" in state:
            state = state["params_ema"]
        elif "params" in state:
            state = state["params"]
        self.model.load_state_dict(state, strict=True)
        self.model.eval().to(self.device)

        print(f"[Enhancer] {model_name} loaded on {self.device} "
              f"({sum(p.numel() for p in self.model.parameters())/1e6:.1f}M params)")

    @torch.no_grad()
    def enhance(self, img_bgr: np.ndarray) -> np.ndarray:
        """
        Upscale a BGR uint8 image. Returns BGR uint8.
        Uses tiling if tile_size > 0 to avoid OOM.
        """
        # BGR -> RGB, uint8 -> float32 [0,1], HWC -> NCHW
        img = img_bgr[:, :, ::-1].astype(np.float32) / 255.0
        img_t = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to(self.device)

        if self.tile_size > 0:
            output_t = self._tile_forward(img_t)
        else:
            output_t = self.model(img_t)

        # NCHW -> HWC, float32 -> uint8, RGB -> BGR
        output = output_t.squeeze(0).clamp(0, 1).permute(1, 2, 0).cpu().numpy()
        output_bgr = (output[:, :, ::-1] * 255).round().astype(np.uint8)
        return output_bgr

    def _tile_forward(self, img_t: torch.Tensor) -> torch.Tensor:
        """Process image in tiles to save memory."""
        _, _, h, w = img_t.shape
        tile = self.tile_size
        pad = self.tile_pad
        out_h, out_w = h * self.scale, w * self.scale
        output = torch.zeros((1, 3, out_h, out_w), device=self.device)

        tiles_y = math.ceil(h / tile)
        tiles_x = math.ceil(w / tile)

        for ty in range(tiles_y):
            for tx in range(tiles_x):
                # Input tile with padding
                y0 = ty * tile
                x0 = tx * tile
                y1 = min(y0 + tile, h)
                x1 = min(x0 + tile, w)
                y0p = max(y0 - pad, 0)
                x0p = max(x0 - pad, 0)
                y1p = min(y1 + pad, h)
                x1p = min(x1 + pad, w)

                tile_in = img_t[:, :, y0p:y1p, x0p:x1p]
                tile_out = self.model(tile_in)

                # Remove padding from output
                oy0 = (y0 - y0p) * self.scale
                ox0 = (x0 - x0p) * self.scale
                oy1 = oy0 + (y1 - y0) * self.scale
                ox1 = ox0 + (x1 - x0) * self.scale

                out_y0 = y0 * self.scale
                out_x0 = x0 * self.scale
                out_y1 = y1 * self.scale
                out_x1 = x1 * self.scale

                output[:, :, out_y0:out_y1, out_x0:out_x1] = tile_out[:, :, oy0:oy1, ox0:ox1]

        return output


# ============================= Video Processing ==============================

def enhance_video(
    input_path: str,
    output_path: str,
    upsampler: Upsampler,
):
    """Enhance a single video file frame-by-frame."""
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open: {input_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_w = orig_w * upsampler.scale
    out_h = orig_h * upsampler.scale

    print(f"\n[Enhancer] {os.path.basename(input_path)}")
    print(f"  Input:  {orig_w}x{orig_h} @ {fps:.1f} fps, {total_frames} frames")
    print(f"  Output: {out_w}x{out_h} -> {output_path}")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (out_w, out_h))
    if not writer.isOpened():
        print(f"[ERROR] Cannot create output video: {output_path}")
        cap.release()
        return

    pbar = tqdm(total=total_frames, desc="  Enhancing", unit="frame",
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]")

    frame_times = []
    for i in range(total_frames):
        ret, frame = cap.read()
        if not ret:
            break

        t0 = time.time()
        try:
            output = upsampler.enhance(frame)
        except RuntimeError as e:
            if "out of memory" in str(e).lower() or "mps" in str(e).lower():
                print(f"\n  [WARN] OOM at frame {i}, retrying with tile=256...")
                upsampler.tile_size = 256
                output = upsampler.enhance(frame)
            else:
                raise
        dt = time.time() - t0
        frame_times.append(dt)

        writer.write(output)
        pbar.update(1)

        if (i + 1) % 50 == 0 and len(frame_times) > 0:
            avg = sum(frame_times[-50:]) / len(frame_times[-50:])
            remaining = (total_frames - i - 1) * avg
            pbar.set_postfix_str(f"{avg:.2f}s/frame, ETA {remaining/60:.1f}min")

    pbar.close()
    writer.release()
    cap.release()

    total_time = sum(frame_times)
    avg_fps = len(frame_times) / total_time if total_time > 0 else 0
    print(f"  Done in {total_time/60:.1f} min ({avg_fps:.2f} fps)")
    print(f"  Saved: {output_path}")


# ============================= CLI ==========================================

def main():
    parser = argparse.ArgumentParser(
        description="Enhance traffic camera videos using Real-ESRGAN (MPS/CUDA/CPU)"
    )
    parser.add_argument("--input", "-i", required=True,
                        help="Input video file or directory of videos")
    parser.add_argument("--output", "-o", default=None,
                        help="Output directory (default: videos/enhanced/)")
    parser.add_argument("--scale", type=int, default=4, choices=[2, 4],
                        help="Upscale factor (default: 4)")
    parser.add_argument("--model", default="RealESRGAN_x4plus",
                        choices=list(MODEL_URLS.keys()),
                        help="Model name (default: RealESRGAN_x4plus)")
    parser.add_argument("--device", default="auto",
                        choices=["auto", "cuda", "mps", "cpu"],
                        help="Device (default: auto-detect)")
    parser.add_argument("--tile", type=int, default=0,
                        help="Tile size (0=no tiling, use 256 if OOM)")
    args = parser.parse_args()

    # Resolve output directory
    if args.output is None:
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        args.output = os.path.join(project_root, "videos", "enhanced")

    # Auto-select model for 2x scale
    model_name = args.model
    if args.scale == 2 and model_name == "RealESRGAN_x4plus":
        model_name = "RealESRGAN_x2plus"
        print(f"[Enhancer] Auto-selected {model_name} for 2x scale")

    # Build upsampler
    upsampler = Upsampler(
        model_name=model_name,
        device=args.device,
        tile_size=args.tile,
    )

    # Collect input files
    if os.path.isdir(args.input):
        patterns = ["*.mp4", "*.avi", "*.mov", "*.mkv", "*.webm"]
        video_files = []
        for pat in patterns:
            video_files.extend(glob.glob(os.path.join(args.input, pat)))
        video_files.sort()
        video_files = [f for f in video_files if "enhanced" not in f.lower()]
    elif os.path.isfile(args.input):
        video_files = [args.input]
    else:
        print(f"[ERROR] Input not found: {args.input}")
        sys.exit(1)

    if not video_files:
        print("[ERROR] No video files found")
        sys.exit(1)

    print(f"\n{'='*60}")
    print(f"  Real-ESRGAN Video Enhancer")
    print(f"  {len(video_files)} video(s) to process")
    print(f"  Scale: {args.scale}x | Device: {upsampler.device}")
    print(f"{'='*60}")

    for vf in video_files:
        basename = os.path.basename(vf)
        name, ext = os.path.splitext(basename)
        out_path = os.path.join(args.output, f"{name}_enhanced{ext}")
        enhance_video(vf, out_path, upsampler)

    print(f"\nAll done! Enhanced videos saved to: {args.output}")


if __name__ == "__main__":
    main()
