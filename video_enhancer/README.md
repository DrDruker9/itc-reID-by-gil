# Video Enhancer (Real-ESRGAN)

Upscale and denoise traffic camera footage before feeding it to the MTMC pipeline.

Uses **Real-ESRGAN** (4x super-resolution) to take 480x270 video up to 1920x1080.

## Install

```bash
pip install -r video_enhancer/requirements.txt
```

## Usage

Enhance all videos in the `videos/` folder:

```bash
python video_enhancer/enhance.py --input videos/ --output videos/enhanced/
```

Enhance a single video:

```bash
python video_enhancer/enhance.py --input videos/DEK-CCTV-0037.mp4 --output videos/enhanced/
```

### Options

| Flag | Default | Description |
|------|---------|-------------|
| `--input` / `-i` | (required) | Video file or directory |
| `--output` / `-o` | `videos/enhanced/` | Output directory |
| `--scale` | 4 | Upscale factor (2 or 4) |
| `--denoise` | 0.5 | Denoise strength 0-1 |
| `--model` | `RealESRGAN_x4plus` | Model name |
| `--tile` | 0 | Tile size (use 256 if out of memory) |
| `--fp32` | off | Force FP32 precision |

## After enhancing

Update `mtmc_product/config.yaml` to point to the enhanced videos:

```yaml
cameras:
  cam1:
    video_path: "videos/enhanced/DEK-CCTV-0037_enhanced.mp4"
  cam2:
    video_path: "videos/enhanced/DEK-CCTV-0038_enhanced.mp4"
```

## Performance

- ~1-3 sec/frame on Apple Silicon (CPU mode)
- ~30-60 min per 84-second video at 15fps
- CUDA is significantly faster (~0.1-0.3 sec/frame)
