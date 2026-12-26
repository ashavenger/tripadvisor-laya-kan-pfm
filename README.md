<div align="center">

<a href="https://github.com/ashavenger/tripadvisor-laya-kan-pfm">
  <img src="assets/hero_banner.svg" alt="Laya-KAN-PFM Zero-Leakage Multi-Criteria Hotel Recommender Hero Banner" width="100%"/>
</a>

<br/><br/>

<p align="center">
  <img src="https://img.shields.io/badge/PyTorch-2.7+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/Backbone-ModernBERT--Large%20(421M)-7C3AED?style=for-the-badge&logo=huggingface&logoColor=white" alt="ModernBERT-Large"/>
  <img src="https://img.shields.io/badge/GPU-NVIDIA%20L40S%2048GB%20BF16-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="NVIDIA L40S"/>
  <img src="https://img.shields.io/badge/Dataset-PrefLib%2000040%20(246K)-0EA5E9?style=for-the-badge" alt="PrefLib 00040"/>
  <img src="https://img.shields.io/badge/Similarity-i--NHSM%20(IEEE%202021)-F59E0B?style=for-the-badge" alt="i-NHSM"/>
  <a href="https://github.com/ashavenger/tripadvisor-laya-kan-pfm/releases/tag/v1.0-artifacts">
    <img src="https://img.shields.io/badge/Weights_%26_Graphs-v1.0--artifacts-10B981?style=for-the-badge&logo=github&logoColor=white" alt="GitHub Releases"/>
  </a>
</p>

<p align="center">
  <a href="#-core-innovations"><b>Innovations</b></a> &nbsp;•&nbsp;
  <a href="#%EF%B8%8F-five-stage-system-architecture"><b>5-Stage Architecture</b></a> &nbsp;•&nbsp;
  <a href="#-verified-l40s-results--benchmarks"><b>Results &amp; Plots</b></a> &nbsp;•&nbsp;
  <a href="#%EF%B8%8F-zero-leakage--i-nhsm-defense"><b>Zero-Leakage &amp; i-NHSM</b></a> &nbsp;•&nbsp;
  <a href="#%EF%B8%8F-complete-repository-map"><b>Script Map</b></a> &nbsp;•&nbsp;
  <a href="#-quickstart--reproduction"><b>Quickstart</b></a>
</p>

</div>

---

> [!IMPORTANT]
> **What This Framework Solves:** Audit of [**Nassar et al., *Knowledge-Based Systems* (2020)**](paper_analysis.md) uncovered five major bottlenecks—discarding **67.1%** of interactions containing `-1` unrated aspects, zero review text modeling under **99.94%** sparsity, non-personalized aggregation, two-stage exposure bias, and pointwise MAE mismatch. **`Laya-KAN-PFM v2`** ([`lightning_laya_kan_pfm_v2.py`](lightning_laya_kan_pfm_v2.py)) retains **100%** of interactions with strict causal & leave-one-out leakage controls, cutting validation MAE down to **`0.2661★`** (`val_nll = 0.5943`).

---

## ✨ Core Innovations

<table>
  <tr>
    <td width="50%" valign="top">
      <h3>🧭 1. Geometric Star-Anchor Manifold</h3>
      Replaces unconstrained linear classification heads with <b>metric cosine retrieval on the 64-D unit hypersphere</b>. Physical star levels <code>[1★..5★]</code> are lifted via <code>RatingLifter</code> (16 Gaussian RBFs + 8 Fourier harmonics) and matched against normalized fused queries scaled by learnable temperature <code>τ</code>.
    </td>
    <td width="50%" valign="top">
      <h3>🚧 2. Dual Dissatisfaction Hurdle Gate</h3>
      TripAdvisor ratings exhibit sharp bimodal separation between severe failures (<code>≤ 2★</code>) and satisfactory stays (<code>≥ 3★</code>). A binary hurdle branch gates low vs. high conditional softmax distributions via the law of total probability.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h3>📐 3. Rescaled Spline KAN + PFM</h3>
      Re-maps aspect priors from <code>[1, 5] → [-1, 1]</code> so <b>Kolmogorov-Arnold Splines</b> (SiLU + 8-knot RBF basis) stay active across all score bands, then feeds User, Hotel, Neighbor, Text, KAN, and CF fields into a vectorized <b>15-pair Factorization Machine</b>.
    </td>
    <td width="50%" valign="top">
      <h3>🕸️ 4. Zero-Leakage i-NHSM + ModernBERT</h3>
      Fuses <b>ModernBERT-Large (421M)</b> full-review head+tail slicing (<code>384 + 128 tokens</code>) with multi-criteria <b>i-NHSM</b> (IEEE 2021) similarity graphs, Leave-One-Out Bayesian shrinkage (<code>K=2.0</code>), and strict past-only causal user histories.
    </td>
  </tr>
</table>

<div align="center">
  <br/>
  <img src="assets/star_anchor_manifold_retrieval.jpg" alt="Continuous Star Anchor Manifold Geometric Vector Retrieval" width="84%"/>
  <p><sub><i>Continuous Star Anchor Manifold: Query vector <code>z</code> retrieves spherical cosine affinity against harmonic anchors <code>A_1..A_5</code>, conditioned by the <code>≤ 2★ vs ≥ 3★</code> hurdle gate.</i></sub></p>
</div>

---

## 🏗️ Five-Stage System Architecture

<p align="center">
  <img src="assets/architecture_flow.svg" alt="End-to-End 5-Stage Neural Architecture and Tensor Flow" width="100%"/>
</p>

> Deep mathematical formulations and shape specifications for every layer live in **[`ARCHITECTURE_AND_SYSTEM_DESIGN.md`](ARCHITECTURE_AND_SYSTEM_DESIGN.md)**.

### Architectural Breakdown

| Stage | Key Mechanisms & Mathematical Design | Dimension Spec | Vector Diagram |
| :---: | :--- | :---: | :---: |
| **1** | **Ingestion & Zero-Leakage Context** — Chronological temporal split (`80/10/10`), scraper hygiene (`rating ≥ 1.0`, stripping `'showReview'` JS fragments, `len ≥ 100` → **160,249** clean reviews), LOO Bayesian priors (`K=2.0`), strict past-only `M=10` causal history, & Resnick CF predictor. | `hist: [B, 10, 9]`<br/>`cf_sig: [B, 3]` | [`Stage 1 SVG`](svg/mermaid-diagram%20stage%201.svg) |
| **2** | **Multimodal Encoders & i-NHSM** — Head+tail 512-token ModernBERT pooling, 33-D `RatingLifter` (`1 scalar + 16 RBF + 8 sin/cos` → `64D`), sinusoidal seasonal & city-relative price persona MLP, plus Top-10 i-NHSM graph embedding sum (`compute_inhsm_similarity.py`). | `text: [B, 64]`<br/>`nbr: [B, 64]` | [`Stage 2 SVG`](svg/mermaid-diagram%20stage%202.svg) |
| **3** | **Feature Interaction Branches** — 4-head Aspect Self-Attention with learned `aspect_id_emb` (`[7, 64]`) symmetry breaking, Hotel Tower fusion (`113D → 64D`), User History Attention with `p=0.5` cold-start dropout, & rescaled `[-1, 1]` Spline KAN (`[B, 16]`). | `u, h: [B, 64]`<br/>`k_rep: [B, 16]` | [`Stage 3 SVG`](svg/mermaid-diagram%20stage%203.svg) |
| **4** | **Vectorized PFM & Deep Fusion** — Shared `K=16` subspace mapping across 6 fields, Rendle algebraic identity `0.5 · ((ΣV)² - ΣV²)` computing all 15 pairwise interactions in O(FK), concatenated with `hotel_bias` & skip vectors (`337D → 128D → 64D`). | `pfm: [B, 16]`<br/>`fused: [B, 64]` | [`Stage 4 SVG`](svg/mermaid-diagram%20stage%204.svg) |
| **5** | **Hurdle Manifold & Proper Losses** — Dissatisfaction hurdle gate `p_low = σ(gate)`, L2-normalized spherical cosine logits `(z · Aᵀ)/τ`, hierarchical `probs_5`, Bayes-optimal Discrete Median & EV, trained via `NLL + RPS + 0.5·Gate + 0.3·Aspect`. | `probs_5: [B, 5]`<br/>`asp: [B, 7, 5]` | [`Stage 5 SVG`](svg/mermaid-diagram.%20stage%205svg.svg) |

<details>
<summary><b>🗺️ Interactive Mermaid Pipeline &amp; Full Vector Schematics (Click to Expand)</b></summary>

```mermaid
flowchart LR
    S1["<b>Stage 1</b><br/>Hygiene Filter + LOO Priors<br/>Causal History + i-NHSM CF"] --> S2["<b>Stage 2</b><br/>ModernBERT 421M (512 tok)<br/>33-D RatingLifter + Graph Pool"]
    S2 --> S3["<b>Stage 3</b><br/>Aspect MHA + Cold-Start Attn<br/>Rescaled Spline KAN [-1, 1]"]
    S3 --> S4["<b>Stage 4</b><br/>6-Field PFM (15 Pairs)<br/>Deep Fusion (337D → 64D)"]
    S4 --> S5["<b>Stage 5</b><br/>Hurdle Gate × Star Anchors<br/>NLL + RPS + Masked Aspect CE"]
```

<p align="center">
  <img src="svg/mermaid-diagram.svg" alt="Full End-to-End Pipeline Vector Diagram" width="100%"/>
</p>

</details>

---

## 📊 Verified L40S Results & Benchmarks

### 1. Full Corpus (160,249 Reviews) vs. 30k Subsample (`LayaKANPFM v2`)

Metrics verified directly from [`history_full_sample.json`](history_full_sample.json) and [`history_30k.json`](history_30k.json) (`NVIDIA L40S 48GB`, BF16 mixed precision):

<p align="center">
  <img src="assets/l40s_training_dynamics.png" alt="L40S Training Dynamics across Full Corpus and 30k Subsample" width="100%"/>
</p>

| Epoch | Training Split | Train Loss | Val NLL (↓) | Val MAE Median (↓) | Val MAE EV (↓) | Runtime | Checkpoint Status |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **01** | `30,000 Subsample` | `1.2894` | `0.6230` | `0.2650★` | `0.3410★` | `370.4s` (~6.2m) | Best 30k calibration |
| **02** | `30,000 Subsample` | `0.9804` | `0.6335` | `0.2747★` | `0.3468★` | `370.4s` (~6.2m) | Mild drift |
| **03** | `30,000 Subsample` | `0.7659` | `0.6936` | `0.2800★` | `0.3298★` | `369.5s` (~6.2m) | Overfitting emerging |
| **04** | `30,000 Subsample` | `0.5533` | `0.8713` | `0.2983★` | `0.3278★` | `369.7s` (~6.2m) | Calibration overfit |
| **01** | **`160,249 Full Corpus`** | `1.1114` | **`0.5943`** | **`0.2661★`** | `0.3416★` | `1738.4s` (~29.0m) | 🏆 **Best Checkpoint (`best_val.pt`)** |
| **02** | **`160,249 Full Corpus`** | `0.8956` | `0.6101` | `0.2808★` | `0.3376★` | `1738.0s` (~29.0m) | Well-calibrated |
| **03** | **`160,249 Full Corpus`** | `0.6739` | `0.6914` | `0.2707★` | `0.3070★` | `1737.7s` (~29.0m) | Sharp EV gain |
| **04** | **`160,249 Full Corpus`** | `0.4411` | `1.0049` | `0.2865★` | **`0.2963★`** | `1737.6s` (~29.0m) | Lowest EV MAE; NLL drifts |

### 2. Cross-Generation Error & Top-K Ranking Comparison

<p align="center">
  <img src="assets/benchmark_comparison.png" alt="Overall MAE and Top-K Ranking Comparison" width="100%"/>
</p>

| Model / Generation | Dataset Split Scope | Overall MAE (↓) | MAP@10 (↑) | MRR@10 (↑) | FCP (↑) | Artifact Source |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **SlopeOne** | Filtered 81k Test | `0.9160★` | `0.3006` | `0.7502` | `0.5096` | [`paper_analysis.md`](paper_analysis.md) |
| **SVD++** | Filtered 81k Test | `0.8222★` | `0.3483` | `0.7513` | `0.5092` | [`paper_analysis.md`](paper_analysis.md) |
| **CAMC-Net Precursor** | **Full 246k Real-World Test** | `0.8110★` | **`0.9317`** | **`0.8672`** | **`0.6443`** | [`evaluation_results.json`](evaluation_results.json) |
| **SVD** | Filtered 81k Test | `0.8071★` | `0.3935` | `0.7272` | `0.5024` | [`paper_analysis.md`](paper_analysis.md) |
| **Nassar et al. (KBS 2020)** | Filtered 81k Test | `0.7552★` | `0.4643` | `0.7664` | `0.5126` | [`paper_analysis.md`](paper_analysis.md) |
| **`Laya-KAN-PFM v2` (EV)** | Temporal Val (`160k` Train, Ep4) | **`0.2963★`** *(Val)* | — | — | — | [`history_full_sample.json`](history_full_sample.json) |
| **`Laya-KAN-PFM v2` (Med)** | Temporal Val (`160k` Train, Ep1) | **`0.2661★`** *(Val)* | — | — | — | [`history_full_sample.json`](history_full_sample.json) |

<details>
<summary><b>📈 View Precursor CAMC-Net 7-Aspect Profile &amp; 30-Epoch Curve (Click to Expand)</b></summary>
<br/>
<p align="center">
  <img src="assets/aspect_and_camc_profile.png" alt="Granular 7-Aspect Profile and Precursor CAMC-Net 30-Epoch Curve" width="100%"/>
</p>
<p><sub>Full 30-epoch precursor trajectory logged in <a href="training_log.csv"><code>training_log.csv</code></a> and summarized in <a href="training_summary.md"><code>training_summary.md</code></a>.</sub></p>
</details>

> [!NOTE]
> **Evaluation Honesty:** The full 160k run on NVIDIA L40S checkpointed `best_val.pt` (`0.5943` Val NLL / `0.2661★` Val Median MAE, packaged inside `runs_results.zip`) across Epochs 1–4. Final one-shot test inference on `test_temporal.parquet` using `best_val.pt` can be triggered directly from [Release `v1.0-artifacts`](https://github.com/ashavenger/tripadvisor-laya-kan-pfm/releases/tag/v1.0-artifacts).

---

## 🛡️ Zero-Leakage & i-NHSM Defense

| Problem in Conventional Pipelines | Why Naive Methods Fail | Solution in This Repository |
| :--- | :--- | :--- |
| **Target Mean Leakage** | Row's own target `y_i` stays inside the hotel average, turning training into memorization. | **Leave-One-Out Shrinkage (`K=2.0`):** Subtracts `(y_i, a_i)` on train rows and pulls low-count hotels toward global priors. |
| **Temporal / Cyclic User Leakage** | Future reviews or duplicate reviews of the same hotel leak ground truth through history encoders. | **Strict Causal Filter:** Allows only `date_past < date_current` and `hotel_past ≠ hotel_current`. |
| **Raw Cosine Scale Bias** | Star ratings `[1..5]` have no negative quadrant; generous (`[4,5,4]`) vs. strict (`[1,2,1]`) or opposite raters still score high raw cosine. | **Multi-Criteria i-NHSM (`compute_inhsm_similarity.py`):** Multiplies Hyperbolic Proximity, Significance (CPCC midpoint `3.0`), Singularity (PCC user mean), IRP, &amp; Jaccard support. |
| **Cold-Start History Reliance** | Attention heads overfit frequent travelers and degrade on 0-history guests. | **Cold-Start Simulation Dropout (`p=0.5`):** Randomly masks `agg_hist` during training so `persona_mlp` stays predictive alone. |

---

## 🗂️ Complete Repository Map

<details>
<summary><b>📁 Explore All 43 Python Scripts, Technical Docs, Interactive Explorer &amp; Schematics (Click to Expand)</b></summary>

### 1. Core Production & Data Engineering Scripts
* [`lightning_laya_kan_pfm_v2.py`](lightning_laya_kan_pfm_v2.py) — **Primary v2 Trainer (929 lines):** Head+tail 512-token ModernBERT encoder, LOO shrinkage, causal history, `KANLinear`, 6-field PFM, Hurdle + Star Anchors, paired bootstrap stats.
* [`main.py`](main.py) — **Audited Self-Contained Runner (821 lines):** End-to-end L40S pipeline with 256-token dynamic batching and on-the-fly graph construction.
* [`lightning_ai_laya_tripadvisor_l40s.py`](lightning_ai_laya_tripadvisor_l40s.py) — Early L40S BF16 `convaiinnovations/laya` + KAN + PFM trainer.
* [`compute_inhsm_similarity.py`](compute_inhsm_similarity.py) — Computes the full multi-criteria **i-NHSM** hotel-hotel similarity matrix & Top-10 neighborhood graph.
* [`prepare_and_split.py`](prepare_and_split.py) & [`create_temporal_split.py`](create_temporal_split.py) — Raw PrefLib `.dat` parser (handling quoted/unquoted price commas like `1,438`) and chronological 80/10/10 Parquet splitters.
* [`encode_hotel_texts.py`](encode_hotel_texts.py) & [`encode_hotel_tokens_temporal.py`](encode_hotel_tokens_temporal.py) — Precompute 384-d `all-MiniLM-L6-v2` semantic hotel vectors.

### 2. Precursor, Ablation & Architectural Evolution Scripts
* **CAMC-Net Baseline Generation:** `train_camc_net.py`, `train_ordinal_camc.py`, `run_micro_test.py` ([`architecture.md`](architecture.md) · [`training_summary.md`](training_summary.md))
* **Representation, Manifold & Energy Matching:** `run_contextual_persona_dl_test.py`, `run_discrete_hurdle_aspect_micro_test.py`, `run_kan_pfm_micro_test.py`, `run_kan_pfm_energy_matching.py`, `run_kan_pfm_energy_matching_all_stars.py`, `run_mconfig_energy_kan.py`, `run_high_dimensional_manifold_recommender.py`, `run_normalized_space_recommender.py`, `run_inductive_micro_test.py`, `run_full_transnets_micro_test.py`, `run_production_blueprint_micro_test.py`, `run_transformer_cross_attention_kan_pfm.py`, `run_unified_inhsm_recommender.py`, `run_unified_inhsm_natural_train.py`, `benchmark_ramanujan_mock_theta_kan.py`
* **Laya Integration & MovieLens Validation:** `train_lightning_ai_laya_finetune.py`, `run_full_highdim_kan_transformer_pfm.py`, `run_laya_highdim_kan_transformer_pfm.py`, `run_full_clean_laya_kan_transformer_pfm.py`, `run_laya_integrated_recommender_test.py`, `run_scaled_laya_selective_recommender.py`, `run_movielens_highdim_kan_transformer_pfm.py`, `run_new_split_benchmark.py`
* **Gradient Integrity & Inspection Diagnostics:** `verify_backpropagation_and_gradients.py`, `benchmark_advanced_backpropagation.py`, `benchmark_chained_backpropagation.py`, `test_rating_methods_benchmark.py`, `test_laya_user_personas_battery.py`, `test_clean_reviews_laya.py`, `test_real_reviews_laya.py`, `get_dataset_examples.py`, `measure_buckets.py`

### 3. Documentation & Interactive Visuals
* [`ARCHITECTURE_AND_SYSTEM_DESIGN.md`](ARCHITECTURE_AND_SYSTEM_DESIGN.md) — Complete system design, math & Mermaid breakdowns
* [`dataset_explorer.html`](dataset_explorer.html) & [`dataset_inspector.md`](dataset_inspector.md) — Standalone interactive record browser UI & qualitative examples
* [`paper_analysis.md`](paper_analysis.md) & [`flaw.md`](flaw.md) — Structured teardown of Nassar et al. (*KBS*, 2020)

</details>

---

## ⚡ Quickstart & Reproduction

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/ashavenger/tripadvisor-laya-kan-pfm.git
cd tripadvisor-laya-kan-pfm
pip install -r requirements.txt
```

> [!TIP]
> Pass `--backbone answerdotai/ModernBERT-large` to run immediately via standard HuggingFace `transformers`. Using `--backbone laya` uses the Convai `laya` ModernBERT-Large package.

### 2. Download Checkpoints, Graphs & Temporal Splits
Heavy `.pt` checkpoints (`1.58 GB` `best_val.pt` in `runs_results.zip`) and temporal `.parquet` splits are hosted cleanly under **[Release `v1.0-artifacts`](https://github.com/ashavenger/tripadvisor-laya-kan-pfm/releases/tag/v1.0-artifacts)**:

```bash
# Download all checkpoints, precomputed i-NHSM matrices, and temporal Parquet splits
gh release download v1.0-artifacts -R ashavenger/tripadvisor-laya-kan-pfm
```
Extract `precomputed_tensors_and_graphs.zip` and `tripadvisor_temporal_splits.zip` into the repository root so `./data/` contains `train_temporal.parquet`, `val_temporal.parquet`, `test_temporal.parquet`, `inhsm_similarity_matrix.pt`, `inhsm_neighborhood_graph.pt`, and `hotel_to_idx.json`.

### 3. Train or Benchmark
```bash
# Full-corpus NVIDIA L40S run (512 tokens, BF16, Leave-One-Out + Causal History)
python lightning_laya_kan_pfm_v2.py \
  --backbone answerdotai/ModernBERT-large \
  --train_samples 200000 \
  --val_samples 25000 \
  --test_samples 25000 \
  --batch_size 64 \
  --epochs 5

# Quick 30k smoke verification run
python lightning_laya_kan_pfm_v2.py --train_samples 30000 --val_samples 3000 --test_samples 5000 --epochs 4
```

### 4. Interactive Dataset Explorer
Open [`dataset_explorer.html`](dataset_explorer.html) in any browser to filter and inspect curated PrefLib 00040 records (Family, Business, Luxury `$1,438/night` Paris, Budget `$64/night` San Francisco, and `-1` Sparse Aspect examples).

---

<details>
<summary><b>📄 Citation &amp; Reference Baseline</b></summary>

```bibtex
@misc{ashavenger2026layakanpfm,
  title   = {Laya-KAN-PFM: Zero-Leakage Multi-Criteria Hotel Recommender via Hurdle-Gated Spherical Star-Anchor Retrieval},
  author  = {ashavenger},
  year    = {2026},
  url     = {https://github.com/ashavenger/tripadvisor-laya-kan-pfm}
}
```
* **Baseline Compared:** Nour Nassar, Assef Jafar, & Yasser Rahhal, *"A novel deep multi-criteria collaborative filtering model for recommendation system"*, Knowledge-Based Systems (Elsevier), Vol. 187, 2020 ([DOI: 10.1016/j.knosys.2019.06.019](https://doi.org/10.1016/j.knosys.2019.06.019)).
* **Similarity Formulation:** Rabi Shaw, Dibyam Kumar Agrawal, & Bidyut Kr. Patra, *"An Effective Similarity Measure for Improving Performance of User Based Collaborative Filtering"* (i-NHSM, IEEE, 2021).
* **Dataset:** PrefLib 00040 — TripAdvisor Data (Hongning Wang et al., KDD 2010/2011).

</details>

<div align="center">
  <br/>
  <sub>Engineered for leak-free evaluation &amp; reproducible deep multi-criteria recommendation • <a href="https://github.com/ashavenger/tripadvisor-laya-kan-pfm/releases/tag/v1.0-artifacts">Release v1.0-artifacts</a></sub>
</div>
