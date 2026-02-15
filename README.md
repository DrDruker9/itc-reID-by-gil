# CLIP-SENet Vehicle Re-ID + MTMC Product (Submission)

Vehicle re-identification and multi-camera tracking based on [CLIP-SENet](https://arxiv.org/abs/2502.16815). This submission uses the **CityFlowV2 dataset** and the **CityFlow-trained CLIP-SENet** checkpoint only.

---

## Contents

- **Datasets:** CityFlowV2 under `data/cityflow_v2/extracted/` (train/validation/test splits, S01–S06, cameras c001–c046).
- **Model:** Only the **CityFlow-trained** checkpoint is used: `checkpoints/clip_senet_cityflow.pth` (see [Checkpoints](#checkpoints)).
- **Architecture:** Full CLIP-SENet code is in `clip_senet/` (model, backbone, SEM, AFEM, losses, evaluation).
- **App:** MTMC dashboard runs detection, tracking, and cross-camera re-ID; works with the CityFlow checkpoint and two input videos.
- **Example videos:** Pre-generated re-ID examples (same vehicle across two cameras) are in `results/reid_example_c001_c002/`, `results/reid_example_c001_c004/`, `results/reid_example_c004_c005/` (side-by-side images and MTMC videos).

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

Requires Python 3.10+ and PyTorch (CUDA or MPS for GPU).

### 2. Checkpoint

Place the CityFlow-trained checkpoint at:

```
checkpoints/clip_senet_cityflow.pth
```

See **Checkpoints** below.

### 3. Run the MTMC app

From the **project root**:

```bash
python -m mtmc_product.run --config mtmc_product/config.yaml
```

Open **http://localhost:8080** in your browser.

- **Upload** two video files (Camera 1 and Camera 2), or place videos in `videos/` and set paths in `mtmc_product/config.yaml`.
- Click **Start** to run detection, tracking, and cross-camera re-ID.
- Matches and crops are saved to `results/mtmc_matches/`.

Config uses relative paths: `checkpoints/clip_senet_cityflow.pth` and `videos/...` (or upload via the UI).

---

## Checkpoints

Only the **CityFlow-trained** model is used in this submission:

| File | Description |
|------|-------------|
| `checkpoints/clip_senet_cityflow.pth` | CLIP-SENet fine-tuned on CityFlowV2 (from VeRi776 pretrain). Used by the app and all CityFlow evaluation scripts. |

Place this file in the `checkpoints/` directory. See `checkpoints/README.md`.

---

## Dataset (CityFlowV2)

Dataset root: **`data/cityflow_v2/extracted/`**

- **train/** — S01, S04, etc.; each scene has cameras (e.g. c001, c002) with `vdo.avi`, `gt/gt.txt`, etc.
- **test/** — S06 with c041–c046 (no public GT).
- Structure follows AI City Challenge Track 1 (MTMC tracking). See `data/cityflow_v2/extracted/ReadMe.txt` if present.

---

## CityFlow evaluation and example videos

- **Two-camera ReID (with GT):**  
  `python scripts/eval_cityflow_2cam.py --data-root data/cityflow_v2/extracted --ckpt checkpoints/clip_senet_cityflow.pth --scene S01 --cam-a c001 --cam-b c002`

- **Test set (S06) submission:**  
  `python scripts/eval_cityflow_testset.py --data-root data/cityflow_v2/extracted --ckpt checkpoints/clip_senet_cityflow.pth`

- **Example videos** (same vehicle in two cameras) are under `results/reid_example_c001_c002/`, `results/reid_example_c001_c004/`, `results/reid_example_c004_c005/` (generated with the CityFlow model). See `results/CityFlowV2_results_table.md` for metrics.

---

## Project structure

```
.
├── README.md
├── requirements.txt
├── checkpoints/                    # Place clip_senet_cityflow.pth here
│   └── README.md
├── data/
│   └── cityflow_v2/extracted/      # CityFlowV2 dataset
├── clip_senet/                     # Re-ID architecture (saved)
│   ├── model.py                    #   CLIP-SENet
│   ├── backbone.py                 #   ResNeXt101-IBN-a
│   ├── sem.py                      #   Semantic Extraction (CLIP)
│   ├── afem.py                     #   Adaptive Fine-grained Module
│   ├── losses.py
│   ├── evaluate.py
│   └── data/
├── configs/                         # Training configs
├── mtmc_product/                   # MTMC app
│   ├── run.py
│   ├── config.yaml                 #   Uses checkpoints/clip_senet_cityflow.pth
│   ├── pipeline.py
│   ├── tracker.py
│   ├── feature_extractor.py
│   ├── matcher.py
│   └── web/
├── scripts/
│   ├── eval_cityflow_2cam.py       # Two-camera ReID (GT)
│   ├── eval_cityflow_testset.py   # Test set submission
│   ├── make_mtmc_video.py          # MTMC example videos
│   ├── make_reid_example.py
│   ├── make_reid_video.py
│   └── train.py
├── notebooks/
│   ├── train_clip_senet_colab.ipynb
│   └── train_cityflow_colab.ipynb
├── results/
│   ├── CityFlowV2_results_table.md
│   ├── reid_example_c001_c002/     # Example outputs (CityFlow model)
│   ├── reid_example_c001_c004/
│   ├── reid_example_c004_c005/
│   ├── eval_cityflow_*_cityflow_ckpt.json
│   ├── eval_cityflow_testset.json
│   ├── eval_cityflow_testset.txt
│   └── mtmc_matches/               # App output (matches + crops)
└── videos/                         # Optional; or use app upload
```

---

## Architecture (CLIP-SENet)

- **ResNeXt101-IBN-a** backbone → 2048-d appearance features  
- **SEM** — frozen CLIP ViT-B/32 → 512-d semantic features  
- **AFEM** — adaptive refinement → fused, L2-normalised embedding  
- Implemented in `clip_senet/model.py`, `backbone.py`, `sem.py`, `afem.py`.

Training: use `notebooks/train_cityflow_colab.ipynb` for CityFlow fine-tuning (and `train_clip_senet_colab.ipynb` for VeRi776 pretrain if needed).
