# CLIP-SENet Vehicle Re-ID + MTMC Product

End-to-end vehicle re-identification system based on [CLIP-SENet (arXiv:2502.16815)](https://arxiv.org/abs/2502.16815), with a **multi-camera vehicle tracking product** that re-identifies vehicles across two traffic cameras with temporal scoring.

---

## Benchmark Results (VeRi-776)

| Metric | Ours (no re-rank) | Ours (re-rank) | Paper (no re-rank) | Paper (re-rank) |
|--------|-------------------|----------------|--------------------| --------------- |
| **mAP** | 73.24% | 76.54% | 84.8% | 92.9% |
| **Rank-1** | 91.78% | 92.79% | 97.4% | 98.7% |
| **Rank-5** | 97.08% | 95.65% | — | — |
| **Rank-10** | 98.15% | 97.74% | — | — |

- **Checkpoint:** `clip_senet_veri776-2.pth` (40 epochs, A100, ResNeXt101-IBN-a backbone)
- **Full results JSON:** `results/eval_veri776.json`
- **Retrieval crops (50 queries, top-10 each):** `results/eval_crops/`
  - Each query folder contains the query image + 10 gallery retrievals, labelled `correct` / `wrong`
  - Summary: `results/eval_crops/retrieval_results.json`

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

Requires Python 3.10+ and PyTorch with MPS (Apple Silicon) or CUDA support.

### 2. Download the VeRi-776 dataset (for evaluation)

```bash
pip install kagglehub
python -c "import kagglehub; print(kagglehub.dataset_download('abhyudaya12/veri-vehicle-re-identification-dataset'))"
```

### 3. Run evaluation with retrieval crops

```bash
python scripts/eval_local.py \
  --ckpt clip_senet_veri776-2.pth \
  --data <VERI_DATA_ROOT> \
  --image-size 320 \
  --rerank \
  --save-crops \
  --num-vis 50 \
  --top-k 10
```

This runs on **MPS** (Apple Silicon) or CUDA automatically. Results and crops are saved to `results/`.

### 4. Run the MTMC product (multi-camera dashboard)

```bash
python -m mtmc_product.run --config mtmc_product/config.yaml
```

Open **http://localhost:8080** in your browser.

#### Using the dashboard:

1. **Upload two video files** using the upload panel at the top (Camera 1 and Camera 2)
2. Adjust **Expected Travel Time**, **Tolerance**, and **Min Confidence** as needed
3. Click **Start** to begin processing
4. Watch real-time detection, tracking, and cross-camera matches appear in the dashboard
5. Match crops and results are automatically saved to `results/mtmc_matches/`

---

## How It Works

### CLIP-SENet Architecture (Re-ID model)

1. **ResNeXt101-IBN-a backbone** extracts appearance features (2048-d)
2. **SEM (Semantic Extraction Module)** uses a frozen CLIP ViT-B/32 encoder to get semantic features (512-d)
3. **AFEM (Adaptive Fine-grained Enhancement Module)** refines semantic features with learnable group weights
4. Features are fused and L2-normalised for retrieval

### MTMC Product Pipeline

1. **Detection** — YOLOv8 detects all COCO vehicle classes (car, truck, bus, motorcycle, bicycle)
2. **Tracking** — BoT-SORT assigns per-camera track IDs
3. **Feature Extraction** — CLIP-SENet extracts 2048-d embeddings from best crops
4. **Cross-Camera Matching** — Departed tracks from cam 1 are matched to new tracks on cam 2:
   - `S_app = cosine_similarity(feat_a, feat_b)` — appearance similarity
   - `S_time = exp(-(dt - mu)^2 / (2*sigma^2))` — Gaussian temporal plausibility
   - `confidence = S_app * (time_floor + (1 - time_floor) * S_time)` — appearance-first scoring

---

## Project Structure

```
.
├── README.md                       # This file
├── requirements.txt                # Python dependencies
├── clip_senet/                     # Re-ID model implementation
│   ├── model.py                    #   Full CLIP-SENet model
│   ├── backbone.py                 #   ResNeXt101-IBN-a backbone
│   ├── sem.py                      #   Semantic Extraction Module (CLIP)
│   ├── afem.py                     #   Adaptive Fine-grained Enhancement Module
│   ├── losses.py                   #   Smooth CE + Supervised Contrastive Loss
│   ├── evaluate.py                 #   mAP, CMC, k-reciprocal re-ranking
│   └── data/                       #   VeRi-776 dataloaders
├── scripts/
│   └── eval_local.py               # Local evaluation script (saves results + crops)
├── notebooks/
│   └── train_clip_senet_colab.ipynb # Google Colab training notebook
├── configs/
│   └── clip_senet.yaml             # Training configuration
├── mtmc_product/                   # Multi-camera product
│   ├── run.py                      #   Entry point
│   ├── config.yaml                 #   Product configuration
│   ├── pipeline.py                 #   Main processing pipeline
│   ├── tracker.py                  #   BoT-SORT single-camera tracker
│   ├── feature_extractor.py        #   CLIP-SENet inference wrapper
│   ├── matcher.py                  #   Cross-camera appearance+temporal matcher
│   └── web/                        #   Flask dashboard (HTML/CSS/JS + SSE)
├── video_enhancer/                 # 4x super-resolution with Real-ESRGAN
│   └── enhance.py
├── results/                        # Evaluation outputs
│   ├── eval_veri776.json           #   Benchmark results JSON
│   ├── eval_crops/                 #   Retrieval visualisations (query + top-k gallery)
│   └── mtmc_matches/               #   MTMC match crops + matches.json
└── gils_learning/                  # Theory, math, and architecture documentation
```

---

## Training (Google Colab)

Use `notebooks/train_clip_senet_colab.ipynb`:

1. Upload the project to Colab
2. Set Runtime to GPU (A100 recommended for best results)
3. Run all cells — GPU-aware auto-tuning sets batch size and epochs automatically
4. Download the checkpoint `.pth` file when done

---

## Theory & Math

See `gils_learning/` for deep theoretical documentation with equations, figures, and intuitions covering:
- ResNeXt101-IBN-a backbone
- CLIP vision encoder
- Supervised Contrastive Loss
- k-reciprocal re-ranking
- Full architecture and data flow
