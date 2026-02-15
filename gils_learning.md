# CLIP-SENet: Theory, Math, and Algorithms

**Paper:** [CLIP-SENet: CLIP-based Semantic Enhancement Network for Vehicle Re-identification](https://arxiv.org/abs/2502.16815) (arXiv:2502.16815v1).

This document collects the **theoretical background**, **formulas**, and **algorithms** used in the paper for implementation reference.

---

## 1. Task: Vehicle Re-Identification

**Goal:** Given a **query** image of a vehicle, retrieve all images of the **same vehicle** (same identity) from a **gallery** of images taken by different cameras. No overlap between query and gallery cameras.

**Metrics:**
- **mAP** (mean Average Precision): area under precision–recall for each query, then averaged.
- **Rank-k:** percentage of queries whose first correct match appears in the top-k results.

**Paper ref.:** Introduction; Section IV-B “Evaluation”.

---

## 2. High-Level Idea

- **Appearance features** from a CNN (ResNeXt101-IBN) capture local visual details.
- **Semantic features** from a CLIP-style image encoder (TinyCLIP) capture high-level, transferable semantics (e.g. vehicle type, color) **without** any text or attribute labels.
- Raw semantic features are **noisy**; the **AFEM** module refines them with learnable group-wise weights.
- **Fusion:** semantic (refined) + appearance → final embedding; train with **smooth cross-entropy** + **supervised contrastive** loss.

**Paper ref.:** Abstract; Section III intro; Fig. 1.

---

## 3. Architecture and Data Flow

```mermaid
flowchart TB
  subgraph input [Input]
    X["[X]_N  (batch of vehicle images)"]
  end
  subgraph cnn [CNN Backbone - Section III-A Eq.1]
    f_backbone["f_backbone(· ; θ)"]
    GAP["Global Average Pooling"]
    Ta["T^a ∈ R^{N×D}  appearance features"]
  end
  subgraph sem [SEM - Section III-B Eq.2-3]
    TinyCLIP["TinyCLIP image encoder I(· ; ε)"]
    Ts["T^s  raw semantic features"]
    concat["Concatenate T^s ⊕ T^a"]
    FC_fusion["FC layer"]
    Tu["T^u ∈ R^{N×2048}  fused features"]
  end
  subgraph afem [AFEM - Section III-C Eq.4]
    f_linear["f_linear: Linear+BN+ReLU"]
    groups["Split into G+1 groups"]
    weights["Learnable weights w_i"]
    weighted_sum["Σ_i w_i ⊗ f_linear(T^s)"]
    add_afem["Element-wise add"]
    Tsp["T^s'  refined semantic features"]
  end
  subgraph final [Final - Section III-C Eq.5]
    add_final["T = T^u + T^s'  element-wise"]
    T["T  final representation"]
    classifier["Classifier FC"]
    y_hat["Predicted logits ŷ"]
  end
  subgraph loss [Loss - Section III-C Eq.6-8]
    L_CE["L_CE  smooth cross-entropy"]
    L_SupCon["L_SupCon  supervised contrastive"]
    L["L = L_CE + L_SupCon"]
  end
  X --> f_backbone
  f_backbone --> GAP
  GAP --> Ta
  X --> TinyCLIP
  TinyCLIP --> Ts
  Ts --> concat
  Ta --> concat
  concat --> FC_fusion
  FC_fusion --> Tu
  Ts --> f_linear
  f_linear --> groups
  groups --> weights
  weights --> weighted_sum
  f_linear --> add_afem
  weighted_sum --> add_afem
  add_afem --> Tsp
  Tu --> add_final
  Tsp --> add_final
  add_final --> T
  T --> classifier
  classifier --> y_hat
  y_hat --> L_CE
  T --> L_SupCon
  L_CE --> L
  L_SupCon --> L
```

**Data flow (tensor shapes, typical):**
- Input: `[X]_N` → (N, 3, 320, 320).
- `T^a`: (N, 2048).
- `T^s`: (N, dim_semantic) e.g. 512 or 768 (TinyCLIP ViT-B/32).
- After concat: (N, 2048 + dim_semantic) → FC → `T^u`: (N, 2048).
- AFEM on `T^s` → `T^s'`: same dim as semantic (then project or broadcast to 2048 if needed; paper adds `T^s'` to fused, so dims match after a projection in AFEM or `T^s'` is 2048).
- `T = T^u + T^s'`: (N, 2048).
- Classifier: 2048 → num_classes (vehicle IDs).

**Paper ref.:** Fig. 2; Section III-A to III-C.

---

## 3.1 Detailed Architecture Diagram (Data Flow)

```mermaid
flowchart LR
  subgraph inputs [Input]
    X["X: (N,3,320,320)"]
  end
  subgraph backbone [CNN Backbone Eq.1]
    B["ResNeXt101-IBN"]
    GAP["GAP"]
    Ta["T^a (N,2048)"]
  end
  subgraph sem_mod [SEM Eq.2-3]
    I["TinyCLIP I(X)"]
    Ts["T^s (N,D_s)"]
    Cat["Concat"]
    FC["FC"]
    Tu["T^u (N,2048)"]
  end
  subgraph afem_mod [AFEM Eq.4]
    Lin["Linear+BN+ReLU"]
    Grp["Groups × w_i"]
    Sum["+"]
    Tsp["T^s'"]
  end
  subgraph out [Output Eq.5]
    Add["T^u + T^s'"]
    T["T (N,2048)"]
    Cls["Classifier"]
    Loss["L_CE + L_SupCon"]
  end
  X --> B
  B --> GAP
  GAP --> Ta
  X --> I
  I --> Ts
  Ts --> Cat
  Ta --> Cat
  Cat --> FC
  FC --> Tu
  Ts --> Lin
  Lin --> Grp
  Grp --> Sum
  Lin --> Sum
  Sum --> Tsp
  Tu --> Add
  Tsp --> Add
  Add --> T
  T --> Cls
  T --> Loss
  Cls --> Loss
```

**Paper ref.:** Fig. 2; Section III.

---

## 4. CNN Backbone (Section III-A)

**Role:** Extract **appearance features** from the image.

**Choice:** ResNeXt with **IBN** (Instance-Batch Normalization) — improves generalization across domains/viewpoints. Final classification layer is **removed**; only feature map → GAP → vector.

**Formula (Eq. 1):**
$$T^a = \mathrm{GAP}(f_{backbone}([X]_N;\theta)) \in \mathbb{R}^{N \times D}$$

- \(f_{backbone}(\cdot;\theta)\): ResNeXt101-IBN without last FC.
- \(\mathrm{GAP}\): global average pooling (spatial dims → 1).
- \(D = 2048\) (ResNeXt101 output dim).

**Paper ref.:** Section III-A; Eq. (1).

---

## 5. Semantic Extraction Module — SEM (Section III-B)

**Role:** Extract **raw semantic** features using a vision–language model’s **image encoder only** (no text, no attribute labels).

**TinyCLIP:** Lightweight CLIP (ViT-B/32) via knowledge distillation; same semantic space as CLIP but fewer parameters. Input: image; output: embedding vector.

**Eq. 2 — Raw semantic features:**
$$T^s = I([X]_N;\varepsilon) \in \mathbb{R}^{N \times D_s}$$

- \(I(\cdot;\varepsilon)\): TinyCLIP image encoder.
- \(D_s\): semantic embedding dim (e.g. 512 for ViT-B/32).

**Eq. 3 — Fusion with appearance:**
$$T^u = \mathrm{FC}\bigl([T^s \oplus T^a]\bigr)$$

- \(\oplus\): concatenation along feature dim → \((N, D_s + D)\).
- FC: linear layer to 2048-d so that \(T^u \in \mathbb{R}^{N \times 2048}\).

Purpose: combine appearance and semantic in one 2048-d vector for downstream AFEM and classifier; fusion helps gradient flow to both encoders.

**Paper ref.:** Section III-B; Eq. (2), Eq. (3); Fig. 2 “SEM” and “fusion”.

---

## 6. Adaptive Fine-Grained Enhancement Module — AFEM (Section III-C)

**Role:** Raw \(T^s\) contains generic and noisy semantic info. AFEM **refines** it by learning which semantic dimensions (groups) help identity discrimination and suppressing others.

**Mechanism:**
- Apply a shared linear+BN+ReLU block: \(f_{linear}(T^s)\).
- Split the output into **G+1 groups** (e.g. \(G=32\)).
- **Learnable weights** \(w_i \in \mathbb{R}^{d_i}\) (one per group, \(d_i\) = group size): initialized e.g. from \(\mathcal{N}(0,1)\), trained with backprop.
- One branch: keep \(f_{linear}(T^s)\); other branch: group-wise weighting then sum. Add both.

**Formula (Eq. 4):**
$$T^{s'} = f_{linear}(T^s) + \sum_{i=0}^{G} w_i \otimes f_{linear}^{(i)}(T^s)$$

- \(f_{linear}\): Linear → BN → ReLU (applied to full \(T^s\) or per group).
- \(f_{linear}^{(i)}(T^s)\): the \(i\)-th group of the linear output (or the same \(f_{linear}(T^s)\) split into groups).
- \(\otimes\): element-wise product (broadcast \(w_i\) to group \(i\)).
- Result \(T^{s'}\): refined semantic features, same dimension as the linear output (then used so that \(T^u + T^{s'}\) is defined; paper may project \(T^{s'}\) to 2048 or use 2048-d semantic after a projection in SEM/AFEM).

**Interpretation:** The sum \(\sum_i w_i \otimes (\ldots)\) acts like **adaptive attention** over semantic groups: some \(w_i\) grow (useful attributes), others shrink (noise).

**Paper ref.:** Section III-C; Eq. (4); Fig. 2 “AFEM”; Table V (ablation on number of groups, best at \(G=32\)).

---

## 7. Final Representation and Classifier (Section III-C)

**Eq. 5 — Final embedding:**
$$T = T^u + T^{s'}$$

Element-wise sum so that \(T \in \mathbb{R}^{N \times 2048}\). This is the **vehicle Re-ID embedding** used for classification and for retrieval (cosine or L2 similarity).

**Classifier:** One linear layer: \(T \mapsto \hat{y} = W\,T + b\) (logits over vehicle IDs). Used only at training for \(L_{CE}\).

**Paper ref.:** Section III-C; Eq. (5).

---

## 8. Losses (Section III-C)

### 8.1 Smooth Cross-Entropy (Eq. 6)

Standard cross-entropy can overfit. **Label smoothing** spreads \(\varepsilon\) mass over other classes:

$$L_{CE} = -\frac{1}{N} \sum_{i=1}^{N} \left[ (1-\varepsilon)\,\gamma_i \log(\hat{y}_i) + \frac{\varepsilon}{N-1} \sum_{j \neq i} \gamma_j \log(\hat{y}_i) \right]$$

- \(\hat{y}_i\): predicted probability for sample \(i\) (softmax over logits).
- \(\gamma_i\): one-hot or soft label for true class (e.g. \(\gamma_i = 1\) for true ID).
- \(\varepsilon = 0.1\): smoothing factor (paper).

With one-hot labels \(y_i\):  
\(L_{CE} = -\frac{1}{N}\sum_i \left[ (1-\varepsilon) \log \hat{y}_{i,y_i} + \frac{\varepsilon}{K-1} \sum_{k \neq y_i} \log \hat{y}_{i,k} \right]\), where \(K\) = num classes.

**Paper ref.:** Section III-C; Eq. (6).

### 8.2 Supervised Contrastive Loss (Eq. 7)

Pull together embeddings of the **same identity**, push apart **different identities**.

$$L_{SupCon} = -\frac{1}{N} \sum_{i=1}^{N} \log \frac{ e^{\langle T_i,\, T_i^+ \rangle / \tau} }{ e^{\langle T_i,\, T_i^+ \rangle / \tau} + \sum_{j \in \mathcal{N}_i} e^{\langle T_i,\, T_j^- \rangle / \tau} }$$

- \(T_i\): anchor embedding.
- \(T_i^+\): positive (same ID as \(i\)); in practice, over a batch, all samples with same ID as \(i\) are positives.
- \(T_j^-\): negatives (different ID).
- \(\langle \cdot,\cdot \rangle\): cosine similarity or dot product (if \(T\) normalized).
- \(\tau\): temperature (scalar).

**In practice:** For each \(i\), in the batch take positives \(\mathcal{P}_i = \{ j : j \neq i,\; \mathrm{ID}_j = \mathrm{ID}_i \}\) and negatives \(\mathcal{N}_i = \{ j : \mathrm{ID}_j \neq \mathrm{ID}_i \}\); then
$$L_{SupCon} = -\frac{1}{N} \sum_{i} \frac{1}{|\mathcal{P}_i|} \sum_{p \in \mathcal{P}_i} \log \frac{ e^{\mathrm{sim}(T_i,T_p)/\tau} }{ \sum_{k \neq i} e^{\mathrm{sim}(T_i,T_k)/\tau} }.$$

**Paper ref.:** Section III-C; Eq. (7); Fig. 3 (ablation: SupCon vs triplet).

### 8.3 Total Loss (Eq. 8)

$$L = L_{CE} + L_{SupCon}$$

**Paper ref.:** Section III-C; Eq. (8); Algorithm 1.

---

## 9. Training Protocol (Section IV-B)

| Item | VeRi-776 | VehicleID / VeRi-Wild |
|------|----------|------------------------|
| Input size | 320×320 | 320×320 |
| Optimizer | Adam | Adam |
| Initial LR | 5e-4 | 3.5e-4 |
| Scheduler | Cosine annealing | WarmupMultiStepLR |
| Epochs | 24 | 120 |
| Batch size | 128 | 128 |
| Sampler | 16 IDs × 8 images per ID | Same idea |

**Paper ref.:** Section IV-B “Implement Details”; Table IV (ablation); Algorithm 1.

---

## 10. Evaluation Protocol (Section IV-B)

- **VeRi-776:** mAP, Rank-1, Rank-5; re-ranking applied (optional).
- **VehicleID:** Rank-1, Rank-5 on Small/Medium/Large test sets.
- **VeRi-Wild:** mAP, Rank-1 on small/medium/large subsets.

**Paper ref.:** Section IV-B “Evaluation”; Table I, III.

---

## 11. Datasets (Section IV-A, Table II)

| Dataset | Images | IDs | Cameras | Attributes |
|---------|--------|-----|---------|------------|
| VeRi-776 | 51,035 | 776 | 20 | type, color, etc. |
| VehicleID | 221,763 | 26,267 | 1 | partial |
| VeRi-Wild | 416,314 | 40,671 | 174 | type, color, etc. |

**VeRi-776:** Train 576 IDs (37,778 imgs); test 200 IDs; 1,678 query images, rest gallery.

**Paper ref.:** Section IV-A; Table II.

---

## 12. Algorithm Summary (Training)

**Paper ref.:** Algorithm 1.

1. **Input:** Training set with vehicle IDs; hyperparameters (lr, \(\varepsilon\), \(\tau\), \(G\), etc.).
2. **For** each epoch:
   - Sample batches (e.g. 16 IDs × 8 images).
   - **Forward:** \(X \to T^a,\, T^s \to T^u,\, T^{s'} \to T = T^u + T^{s'}\).
   - **Loss:** \(L = L_{CE}(\hat{y}, y) + L_{SupCon}(T)\).
   - **Backward:** update backbone, TinyCLIP encoder, AFEM, FC, classifier.
3. **Output:** Trained model (embedding extractor + optional classifier head for eval).

---

## 13. Ablation (Paper Tables IV–VI)

- **Table IV:** SEM + AFEM + CV (camera/viewpoint) each improve mAP; full model 92.9% mAP, 98.7% Rank-1.
- **Table V:** AFEM group number \(G=32\) best (91.7% → 92.9% with CV).
- **Table VI:** ResNeXt101-IBN best among backbones.

**Paper ref.:** Section IV-D; Table IV, V, VI.
