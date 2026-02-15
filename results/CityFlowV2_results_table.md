# CityFlowV2 Evaluation Results

Model: **CLIP-SENet** (checkpoint: `clip_senet_cityflow.pth`, fine-tuned on CityFlowV2 from VeRi776).

---

## 1. Test set (S06) — MTMC pipeline output

*No public ground truth for test; below are run statistics and submission file.*

| Field | Value |
|-------|--------|
| **Split** | test |
| **Scene** | S06 |
| **Cameras** | c041, c042, c043, c044, c045, c046 |
| **Tracklets loaded** | 1,662 |
| **Global IDs assigned** | 1 |
| **Prediction rows** | 151,726 |
| **Output files** | `results/eval_cityflow_testset.json`, `results/eval_cityflow_testset.txt` |

**Note:** This run used default `--sim-threshold 0.5` and merged almost all tracklets into one global ID. For more realistic cross-camera re-ID on test, re-run with a higher threshold, e.g.:

```bash
python scripts/eval_cityflow_testset.py --data-root data/cityflow_v2/extracted --ckpt checkpoints/clip_senet_cityflow.pth --device cpu --sim-threshold 0.75
```

Official test metrics (e.g. IDF1) require submitting `eval_cityflow_testset.txt` to the AI City Challenge.

---

## 2. Training set (S01) — Two-camera ReID metrics (with GT)

*Same checkpoint evaluated on training split where ground truth is available.*

| Scene | Cam A → Cam B | Split | Tracklets (A / B) | Shared IDs | CMC@1 (App+Time) | mAP (App+Time) | CMC@1 (App only) | mAP (App only) |
|-------|----------------|--------|--------------------|------------|-------------------|----------------|-------------------|----------------|
| S01   | c001 → c002    | train | 77 / 69            | 52         | **94.23%**        | **94.70%**     | 94.23%            | 96.47%         |
| S01   | c004 → c005    | train | 81 / 94            | 80         | **97.50%**        | **98.75%**     | 92.50%            | 96.25%         |

- **App+Time:** retrieval restricted by travel-time window (calibrated from GT).
- **App only:** retrieval by appearance similarity only.

---

## 3. Re-ID example (training S01, c001 & c002)

A visual example of the same vehicle re-identified across two cameras is in:

- **`results/reid_example_c001_c002/`** — side-by-side crops from camera c001 and c002 for one shared vehicle ID (from GT).

This demonstrates that the model correctly associates the same car across cameras (training data with known identity).
