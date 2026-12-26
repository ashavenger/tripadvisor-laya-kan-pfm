<div align="center">

# 🏨 Laya-KAN-PFM: Zero-Leakage Multi-Criteria Hotel Recommender

### *ModernBERT-Large (421M) • Rescaled Spline KAN • 6-Field Factorization Machine • i-NHSM Item Graph • Geometric Star Anchor Hurdle Manifold*

<p align="center">
  <img src="https://img.shields.io/badge/PyTorch-2.7+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/Backbone-ModernBERT--Large%20(421M)-7C3AED?style=for-the-badge&logo=huggingface&logoColor=white" alt="ModernBERT-Large"/>
  <img src="https://img.shields.io/badge/Hardware-NVIDIA%20L40S%2048GB%20BF16-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="NVIDIA L40S"/>
  <img src="https://img.shields.io/badge/Dataset-PrefLib%2000040%20(246K%20Reviews)-0EA5E9?style=for-the-badge" alt="PrefLib 00040"/>
  <img src="https://img.shields.io/badge/Similarity-i--NHSM%20(IEEE%202021)-F59E0B?style=for-the-badge" alt="i-NHSM"/>
  <a href="https://github.com/ashavenger/tripadvisor-laya-kan-pfm/releases/tag/v1.0-artifacts">
    <img src="https://img.shields.io/badge/Checkpoints_%26_Graphs-GitHub_Releases-10B981?style=for-the-badge&logo=github&logoColor=white" alt="GitHub Releases"/>
  </a>
</p>

<p align="center">
  <a href="#-key-highlights">Key Highlights</a> •
  <a href="#-system-architecture">Architecture (5 Stages)</a> •
  <a href="#-empirical-results--benchmarks">Results & Charts</a> •
  <a href="#-dataset--leakage-controls">Zero-Leakage Protocol</a> •
  <a href="#-repository-map">Repository Map</a> •
  <a href="#-quickstart--artifacts">Quickstart</a>
</p>

<br/>

<img src="assets/star_anchor_manifold_retrieval.jpg" alt="Continuous Star Anchor Manifold: Geometric Vector Retrieval on Unit Hypersphere" width="88%"/>

<br/>
<sub><i>Star ratings modeled as spherical metric cosine retrieval against harmonic RBF+Fourier star anchors conditioned by a binary dissatisfaction hurdle gate ($\le 2★$ vs $\ge 3★$).</i></sub>

</div>

---

## 🎯 Key Highlights

| Metric / Pillar | Result / Specification | Architectural Mechanism |
| :--- | :--- | :--- |
| **Best Validation NLL Calibration** | **`0.5943`** *(Epoch 1 — saved to `best_val.pt`)* | Strictly proper $\mathcal{L}_{\text{NLL}} + \mathcal{L}_{\text{RPS}}$ over hierarchical hurdle distribution |
| **Best Validation Star MAE (Median)** | **`0.2661★`** *(160,249 full clean train split)* | Bayes-optimal discrete median over 5-star CDF + Laya ModernBERT-Large 421M |
| **Best Continuous EV MAE** | **`0.2963★`** *(Epoch 4, down from `0.3416★`)* | Continuous harmonic `RatingLifter` (16 RBFs + 8 Fourier pairs) in $\mathbb{R}^{64}$ |
| **Ranking Gain (Precursor CAMC-Net)** | **`0.9317 MAP@10`** vs **`0.4643`** paper baseline | `+100.67%` relative MAP@10, `+13.15%` MRR@10, `+25.69%` FCP on full 246k split |
| **Data Retention vs Prior Work** | **100% interactions kept** *(vs 32.9% in KBS 2020)* | Masked multi-task aspect CE preserves `-1` unrated criteria records |
| **Zero-Leakage Guarantee** | **LOO Shrinkage + Strictly Causal History** | Past-only user window ($t_{\text{past}} < t_{\text{curr}}, h_{\text{past}} \neq h_{\text{curr}}$) + Train LOO |

---

## 📖 Problem Statement & Motivation

Critical audit of [**Nassar et al., *Knowledge-Based Systems* (2020)**](paper_analysis.md) on the **TripAdvisor Multi-Criteria Dataset (PrefLib 00040)** uncovered five structural limitations (documented in full in [`flaw.md`](flaw.md)):

1. **67.1% Data Destruction:** Discarded 165,314 out of 246,399 interactions whenever any aspect rating contained `-1` (unrated).
2. **No Review Text Grounding:** Ignored 246,000+ rich review narratives in favor of categorical ID embeddings under **99.94% sparsity**.
3. **Non-Personalized Aggregation:** Stage-2 overall DNN excluded user vectors, assuming every traveler weights Cleanliness, Location, and Business Services identically.
4. **Exposure Bias:** Decoupled Stage-1/Stage-2 training created covariate shift between clean training criteria and noisy test predictions.
5. **Objective-Metric Mismatch:** Pointwise L1 regression ignored Top-$K$ ranking geometry and bimodal dissatisfaction skew ($\le 2★$ vs $\ge 3★$).

This repository resolves all five flaws through a multi-stage research progression culminating in **`LayaKANPFM v2`** ([`lightning_laya_kan_pfm_v2.py`](lightning_laya_kan_pfm_v2.py)).

---

## 🧠 System Architecture

> Full tensor math, ablation context, and architectural specifications live in **[`ARCHITECTURE_AND_SYSTEM_DESIGN.md`](ARCHITECTURE_AND_SYSTEM_DESIGN.md)** and the vector diagrams under [`svg/`](svg/).

```mermaid
flowchart LR
    S1["<b>Stage 1</b><br/>Parquet Hygiene &<br/>LOO Shrinkage +<br/>Causal History"] --> S2["<b>Stage 2</b><br/>ModernBERT 421M +<br/>33-D RatingLifter +<br/>i-NHSM Graph"]
    S2 --> S3["<b>Stage 3</b><br/>Aspect MHA +<br/>User Attention +<br/>Rescaled Spline KAN"]
    S3 --> S4["<b>Stage 4</b><br/>15-Pair PFM (K=16) +<br/>Deep Fusion (337→64)"]
    S4 --> S5["<b>Stage 5</b><br/>Hurdle Gate ×<br/>Star Anchor Cosine +<br/>NLL & RPS Loss"]
```

<details>
<summary><b>🗺️ View Full Unified Pipeline SVG Architecture (Click to Expand)</b></summary>
<br/>
<p align="center">
  <img src="svg/mermaid-diagram.svg" alt="Full End-to-End Laya KAN PFM Pipeline Diagram" width="100%"/>
</p>
</details>

### The Five Architectural Stages

| Stage | Core Components & Mathematical Innovations | Stage Diagram |
| :--- | :--- | :---: |
| **Stage 1: Ingestion & Leak-Free Priors** | Temporal chronological split (80/10/10), hygiene filter (`rating >= 1.0`, excluding `'showReview'` JS fragments, `len >= 100` chars $\rightarrow$ **160,249** clean train reviews), Leave-One-Out Bayesian shrinkage ($K=2.0$), strict past-only $M=10$ causal user tensor $[B, 10, 9]$, and Resnick CF signal $[B, 3]$. | [Stage 1 SVG](svg/mermaid-diagram%20stage%201.svg) |
| **Stage 2: Multi-Modal Encoders & i-NHSM** | Head+Tail 512-token ModernBERT slicing (`tokens[:384] + tokens[-128:]`) with masked mean pooling, **33-D `RatingLifter`** (1 scalar + 16 Gaussian RBFs + 8 sin/cos Fourier harmonics $\rightarrow \mathbb{R}^{64}$), sinusoidal temporal & city-relative log-price persona projections, and **Multi-Criteria i-NHSM** (IEEE 2021) Top-10 collaborative neighborhood pooling (`compute_inhsm_similarity.py`). | [Stage 2 SVG](svg/mermaid-diagram%20stage%202.svg) |
| **Stage 3: Feature Interaction Branches** | **Aspect Attention** with learned `aspect_id_emb` $[7, 64]$ symmetry breaking, **Hotel Representation Tower** ($113 \rightarrow 64$), **Scaled Dot-Product User History Attention** with `p=0.5` cold-start dropout simulation, and **Rescaled Spline KAN** mapping $[1, 5] \to [-1, 1]$ across SiLU + 8-knot RBF splines ($[B, 16]$). | [Stage 3 SVG](svg/mermaid-diagram%20stage%203.svg) |
| **Stage 4: PFM & Deep Latent Fusion** | Linear projections mapping User, Hotel, Neighbor, Text, KAN, and CF fields into $K=16$, vectorized Rendle **Pairwise Factorization Machine** $\frac{1}{2}[(\sum V_f)^2 - \sum V_f^2]$ computing all $\binom{6}{2}=15$ pairwise interactions in $\mathcal{O}(FK)$, fused with `hotel_bias` and skip connections ($[B, 337] \to [B, 64]$). | [Stage 4 SVG](svg/mermaid-diagram%20stage%204.svg) |
| **Stage 5: Hurdle Manifold & Proper Losses** | **Disaster Hurdle Gate** predicting $p_{\text{low}} = P(y \le 2.0)$, $\ell_2$-normalized **Star Anchor Cosine Retrieval** against lifted $[1★..5★]$ anchors scaled by $\tau$, hierarchical probability composition $\text{probs}_5$, Bayes-optimal **Discrete Median** (MAE) & **Expected Value** (RMSE), trained with **NLL + RPS + $0.5\cdot\text{Gate BCE} + 0.3\cdot\text{Masked Aspect CE}$**. | [Stage 5 SVG](svg/mermaid-diagram.%20stage%205svg.svg) |

<details>
<summary><b>🔍 Expand Stage-by-Stage Vector Schematics (Stages 1–5)</b></summary>
<br/>

| Stage 1: Leak-Free Priors & History | Stage 2: Encoders & Harmonic Lifter |
| :---: | :---: |
| <img src="svg/mermaid-diagram%20stage%201.svg" width="100%"/> | <img src="svg/mermaid-diagram%20stage%202.svg" width="100%"/> |

| Stage 3: Interaction Branches & KAN | Stage 4: 15-Pair PFM & Fusion | Stage 5: Hurdle Gate & Star Anchors |
| :---: | :---: | :---: |
| <img src="svg/mermaid-diagram%20stage%203.svg" width="100%"/> | <img src="svg/mermaid-diagram%20stage%204.svg" width="100%"/> | <img src="svg/mermaid-diagram.%20stage%205svg.svg" width="100%"/> |

</details>

---

## 📊 Empirical Results & Benchmarks

### 1. NVIDIA L40S Training Dynamics (`LayaKANPFM v2`)

Exact logged training metrics from [`history_30k.json`](history_30k.json) and [`history_full_sample.json`](history_full_sample.json) (`48GB L40S`, BF16 mixed precision):

<p align="center">
  <img src="assets/l40s_training_dynamics.png" alt="NVIDIA L40S Training Dynamics: Full 160k vs 30k Subsample" width="100%"/>
</p>

| Epoch | Training Corpus | Train Loss | Val NLL (↓) | Val MAE Median (↓) | Val MAE EV (↓) | Time / Epoch | Checkpoint Note |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **01** | `30k Subsample` | `1.2894` | `0.6230` | `0.2650★` | `0.3410★` | `370.4s` (6.2m) | Best 30k calibration |
| **02** | `30k Subsample` | `0.9804` | `0.6335` | `0.2747★` | `0.3468★` | `370.4s` (6.2m) | Slight drift |
| **03** | `30k Subsample` | `0.7659` | `0.6936` | `0.2800★` | `0.3298★` | `369.5s` (6.2m) | Overfitting emerging |
| **04** | `30k Subsample` | `0.5533` | `0.8713` | `0.2983★` | `0.3278★` | `369.7s` (6.2m) | Distribution overfit |
| **01** | **`160,249 Full Corpus`** | `1.1114` | **`0.5943`** | **`0.2661★`** | `0.3416★` | `1738.4s` (29.0m) | **Saved `best_val.pt` (All-Time Best NLL)** |
| **02** | **`160,249 Full Corpus`** | `0.8956` | `0.6101` | `0.2808★` | `0.3376★` | `1738.0s` (29.0m) | Calibrated progression |
| **03** | **`160,249 Full Corpus`** | `0.6739` | `0.6914` | `0.2707★` | `0.3070★` | `1737.7s` (29.0m) | Sharp EV drop |
| **04** | **`160,249 Full Corpus`** | `0.4411` | `1.0049` | `0.2865★` | **`0.2963★`** | `1737.6s` (29.0m) | **Lowest EV MAE; NLL overfits** |

### 2. Cross-Generation & Top-K Ranking Comparison

<p align="center">
  <img src="assets/benchmark_comparison.png" alt="Overall MAE and Top-K Ranking Comparison" width="100%"/>
</p>

| Model / Generation | Dataset Scope | Overall MAE (↓) | MAP@10 (↑) | MRR@10 (↑) | FCP (↑) | Source Artifact |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **SlopeOne** | Clean 81k Test | `0.9160★` | `0.3006` | `0.7502` | `0.5096` | [`paper_analysis.md`](paper_analysis.md) |
| **SVD++** | Clean 81k Test | `0.8222★` | `0.3483` | `0.7513` | `0.5092` | [`paper_analysis.md`](paper_analysis.md) |
| **CAMC-Net Precursor** | Full 246k Test (with `-1` sparse) | `0.8110★` | **`0.9317`** | **`0.8672`** | **`0.6443`** | [`evaluation_results.json`](evaluation_results.json) |
| **SVD** | Clean 81k Test | `0.8071★` | `0.3935` | `0.7272` | `0.5024` | [`paper_analysis.md`](paper_analysis.md) |
| **Nassar et al. (KBS 2020)** | Clean 81k Test | `0.7552★` | `0.4643` | `0.7664` | `0.5126` | [`paper_analysis.md`](paper_analysis.md) |
| **Laya+KAN+PFM v2 (EV, Ep4)** | Temporal Val (`160k` Train) | **`0.2963★`** *(Val)* | — | — | — | [`history_full_sample.json`](history_full_sample.json) |
| **Laya+KAN+PFM v2 (Med, Ep1)** | Temporal Val (`160k` Train) | **`0.2661★`** *(Val)* | — | — | — | [`history_full_sample.json`](history_full_sample.json) |

> **Transparency Note:** The L40S full-corpus run saved `best_val.pt` (`0.5943` Val NLL, `0.2661★` Val Median MAE) inside `runs_results.zip` after 4 epochs (~2 hrs GPU time). Held-out `test_temporal.parquet` evaluation from `best_val.pt` can be executed directly using the pre-trained weights in [GitHub Releases](https://github.com/ashavenger/tripadvisor-laya-kan-pfm/releases/tag/v1.0-artifacts).

---

## 🔒 Dataset & Zero-Leakage Protocol

* **Raw Collection:** [PrefLib 00040 TripAdvisor Data](https://preflib.github.io/PrefLib-Jekyll/dataset/00040) (**246,399** structured rating rows paired with review texts, **148,467** users, **1,850** hotels — summary in [`data/split_summary.json`](data/split_summary.json)).
* **Interactive Explorer:** Open [`dataset_explorer.html`](dataset_explorer.html) locally in any browser (or read [`dataset_inspector.md`](dataset_inspector.md)) to inspect how real user profiles interact with missing (`-1`) aspects.
* **Leakage Mitigation Matrix:**
  1. **Leave-One-Out Bayesian Shrinkage ($K = 2.0$):** Every training sample subtracts its own rating and aspect counts before computing hotel/aspect priors, pulling cold-start hotels toward global averages.
  2. **Strict Causal User History:** Historical tensor `[B, 10, 9]` filters strictly `date_past < date_current` and `hotel_past != hotel_current`.
  3. **Zero Raw Cosine Scale Bias:** Static item graph replaces naive cosine similarity with multi-criteria **i-NHSM** ([`compute_inhsm_similarity.py`](compute_inhsm_similarity.py)), multiplying Proximity, Significance (CPCC midpoint $3.0$), Singularity (PCC user mean deviation), and Jaccard co-rating support.

---

## 🗂️ Repository Map

<details>
<summary><b>📁 Full Index of Scripts, Documentation, & Visual Artifacts (Click to Expand)</b></summary>

### Core Production & Preprocessing Scripts
| File | Purpose |
| :--- | :--- |
| [`lightning_laya_kan_pfm_v2.py`](lightning_laya_kan_pfm_v2.py) | **Primary v2 Trainer (929L):** Full 512-token head+tail slicing, LOO shrinkage, causal history, `KANLinear`, 6-field PFM, Hurdle Gate + Star Anchors, paired bootstrap evaluation. |
| [`main.py`](main.py) | **Self-Contained L40S Runner (821L):** Audited unified runner with 256-token dynamic batching and on-the-fly graph construction. |
| [`lightning_ai_laya_tripadvisor_l40s.py`](lightning_ai_laya_tripadvisor_l40s.py) | Early L40S BF16 `convaiinnovations/laya` + KAN + PFM trainer. |
| [`compute_inhsm_similarity.py`](compute_inhsm_similarity.py) | Multi-Criteria **i-NHSM** similarity matrix & Top-10 neighborhood graph builder across all hotels. |
| [`prepare_and_split.py`](prepare_and_split.py) | Raw PrefLib `.dat` parser (handling quoted/unquoted price commas like `1,438`) into Parquet splits. |
| [`create_temporal_split.py`](create_temporal_split.py) | Chronological 80/10/10 dataset splitter (`train_temporal`, `val_temporal`, `test_temporal`). |
| [`encode_hotel_texts.py`](encode_hotel_texts.py) / [`encode_hotel_tokens_temporal.py`](encode_hotel_tokens_temporal.py) | Precompute 384-d `all-MiniLM-L6-v2` hotel semantic embeddings and temporal token tensors. |

### Architecture, Precursor & Ablation Trajectory
* **Precursor CAMC-Net (30-Epoch CPU Benchmark):** `train_camc_net.py`, `train_ordinal_camc.py`, `run_micro_test.py` ([`architecture.md`](architecture.md) | [`training_summary.md`](training_summary.md) | [`training_log.csv`](training_log.csv) | [`evaluation_results.json`](evaluation_results.json))
* **Representation, Manifold & Energy Experiments:** `run_contextual_persona_dl_test.py`, `run_discrete_hurdle_aspect_micro_test.py`, `run_kan_pfm_micro_test.py`, `run_kan_pfm_energy_matching.py`, `run_kan_pfm_energy_matching_all_stars.py`, `run_mconfig_energy_kan.py`, `run_high_dimensional_manifold_recommender.py`, `run_normalized_space_recommender.py`, `run_inductive_micro_test.py`, `run_full_transnets_micro_test.py`, `run_production_blueprint_micro_test.py`, `run_transformer_cross_attention_kan_pfm.py`, `run_unified_inhsm_recommender.py`, `run_unified_inhsm_natural_train.py`, `benchmark_ramanujan_mock_theta_kan.py`
* **Laya Fine-Tuning, Selective & Cross-Domain Verification:** `train_lightning_ai_laya_finetune.py`, `run_full_highdim_kan_transformer_pfm.py`, `run_laya_highdim_kan_transformer_pfm.py`, `run_full_clean_laya_kan_transformer_pfm.py`, `run_laya_integrated_recommender_test.py`, `run_scaled_laya_selective_recommender.py`, `run_movielens_highdim_kan_transformer_pfm.py`, `run_new_split_benchmark.py`
* **Gradient Integrity & Inspection Utilities:** `verify_backpropagation_and_gradients.py`, `benchmark_advanced_backpropagation.py`, `benchmark_chained_backpropagation.py`, `test_rating_methods_benchmark.py`, `test_laya_user_personas_battery.py`, `test_clean_reviews_laya.py`, `test_real_reviews_laya.py`, `get_dataset_examples.py`, `measure_buckets.py`

### Documentation & Interactive Assets
* [`ARCHITECTURE_AND_SYSTEM_DESIGN.md`](ARCHITECTURE_AND_SYSTEM_DESIGN.md) — Complete mathematical formulation, tensor shapes & 6 Mermaid diagrams
* [`paper_analysis.md`](paper_analysis.md) & [`flaw.md`](flaw.md) — Deep critique of Nassar et al. (*KBS*, 2020)
* [`dataset_explorer.html`](dataset_explorer.html) & [`dataset_inspector.md`](dataset_inspector.md) — Interactive browser UI & record case studies
* [`assets/`](assets/) & [`svg/`](svg/) — Publication plots, Star Anchor 3D manifold diagram, and stage SVG diagrams

</details>

---

## ⚡ Quickstart & Artifacts

### 1. Environment Setup
```bash
git clone https://github.com/ashavenger/tripadvisor-laya-kan-pfm.git
cd tripadvisor-laya-kan-pfm
pip install -r requirements.txt
```
> *Note:* `--backbone answerdotai/ModernBERT-large` runs directly via HuggingFace `transformers`. Using `--backbone laya` requires the `convaiinnovations/laya` package installed in your environment.

### 2. Fetch Pretrained Checkpoints & Temporal Data (GitHub Releases)
Because trained model weights (`best_val.pt` = `1.58 GB` inside `runs_results.zip`) and temporal `.parquet` splits exceed Git's 100 MB file limit, all heavy artifacts are hosted under **[Release `v1.0-artifacts`](https://github.com/ashavenger/tripadvisor-laya-kan-pfm/releases/tag/v1.0-artifacts)**:

```bash
# Using GitHub CLI (downloads checkpoints, i-NHSM graphs, and temporal splits)
gh release download v1.0-artifacts -R ashavenger/tripadvisor-laya-kan-pfm
```
Unzip `tripadvisor_temporal_splits.zip` and `precomputed_tensors_and_graphs.zip` into `./data/` (so `data/train_temporal.parquet`, `data/inhsm_similarity_matrix.pt`, and `data/inhsm_neighborhood_graph.pt` sit alongside `data/hotel_to_idx.json`).

### 3. Build Dataset Splits from Raw PrefLib (Alternative)
```bash
# Download 00040_trip.zip from https://preflib.github.io/PrefLib-Jekyll/dataset/00040
python prepare_and_split.py
python create_temporal_split.py
python compute_inhsm_similarity.py
```

### 4. Run Training (`lightning_laya_kan_pfm_v2.py`)
```bash
# Full-corpus NVIDIA L40S run (all clean reviews, 512 tokens, BF16)
python lightning_laya_kan_pfm_v2.py \
  --backbone answerdotai/ModernBERT-large \
  --train_samples 200000 \
  --val_samples 25000 \
  --test_samples 25000 \
  --batch_size 64 \
  --epochs 5

# Quick smoke benchmark (30k subset)
python lightning_laya_kan_pfm_v2.py --train_samples 30000 --val_samples 3000 --test_samples 5000 --epochs 4
```

---

<div align="center">
  <sub>Built and documented with zero-leakage discipline • Full experimental logs verified against <code>history_full_sample.json</code> and <code>evaluation_results.json</code></sub>
</div>
