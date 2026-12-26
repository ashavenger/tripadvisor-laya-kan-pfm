# End-to-End System Architecture & Deep Representation Design
## Laya (ModernBERT) + KAN + PFM + i-NHSM Hurdle Hotel Rating Framework

---

### Table of Contents
1. [Executive Summary & Problem Formulation](#1-executive-summary--problem-formulation)
2. [Data Hygiene & Zero-Leakage Protocols](#2-data-hygiene--zero-leakage-protocols)
3. [End-to-End Pipeline Architecture (Mermaid)](#3-end-to-end-pipeline-architecture-mermaid)
   * 3.1. Unified Full Pipeline Architecture
   * 3.2. Stage 1: Raw Ingestion & Leak-Free Feature Context
   * 3.3. Stage 2: Low-Level Embeddings & Encodings
   * 3.4. Stage 3: Feature Interaction Branches
   * 3.5. Stage 4: Factorization Machine & Core Fusion
   * 3.6. Stage 5: Dual Hurdle Gating, Star Anchors & Bayes-Optimal Loss
4. [Low-Level Embedding & Encoder Engineering](#4-low-level-embedding--encoder-engineering)
   * 4.1. ModernBERT Text Representation & Dynamic Batching
   * 4.2. Continuous Rating Lifter (RBF + Harmonic Fourier Manifold)
   * 4.3. Tabular, Price, & Sinusoidal Temporal Encodings
   * 4.4. i-NHSM Collaborative Neighborhood Aggregation
5. [Feature Interaction Branches](#5-feature-interaction-branches)
   * 5.1. Aspect Attention with Learned Aspect-ID Embeddings
   * 5.2. Causal User History Attention & Cold-Start Simulation
   * 5.3. Rescaled Spline Kolmogorov-Arnold Network (KAN)
   * 5.4. Pairwise Factorization Machine (PFM) across 6 Subspaces
6. [Hurdle Probability Gating & Star Anchor Manifold](#6-hurdle-probability-gating--star-anchor-manifold)
   * 6.1. The Disaster / Dissatisfaction Hurdle Gate
   * 6.2. Star Anchor Metric Space & Cosine Softmax
   * 6.3. Hierarchical Probability Composition
7. [Bayes-Optimal Inference & Strictly Proper Loss Formulation](#7-bayes-optimal-inference--strictly-proper-loss-formulation)
   * 7.1. Discrete Median vs. Expected Value
   * 7.2. Strictly Proper Multi-Objective Loss Suite
8. [Empirical Results & Production Benchmarks on NVIDIA L40S](#8-empirical-results--production-benchmarks-on-nvidia-l40s)

---

### 1. Executive Summary & Problem Formulation

Predicting hotel review star ratings ($y \in \{1, 2, 3, 4, 5\}$) from multimodal review data (unstructured customer narratives, structured metadata, aspect sub-ratings, user histories, and hotel item-item graphs) presents critical challenges:
1. **Severe Label Skew:** Real-world hospitality datasets are heavily concentrated at 4 and 5 stars (~75%+), causing naive models to collapse toward the global mean/median ($\approx 4.0$).
2. **Feature Leakage Vulnerability:** Standard target encodings inadvertently bleed labels into training features, producing artificially low train error that collapses under out-of-distribution evaluation.
3. **Non-Proper Scoring Metrics:** Optimizing MSE or arbitrary L1 penalties distorts predicted probabilities, invalidating downstream risk assessment.

This architecture provides a mathematically rigorous, zero-leakage pipeline combining:
* **ModernBERT-Large (421M)** for full-text semantic encoding.
* **Continuous Gaussian-RBF Spline KAN** for nonlinear aspect prior modeling.
* **Vectorized Pairwise Factorization Machines (PFM)** across 6 distinct semantic fields.
* **i-NHSM Item-Item Graph Neural Aggregation** for collaborative filtering signals.
* **Dual Hurdle Gating ($\le 2★$ vs $\ge 3★$)** over a learned **Harmonic Star Anchor Manifold**.

---

### 2. Data Hygiene & Zero-Leakage Protocols

To guarantee statistical validity, all historical statistics and priors are generated with zero future information or self-target contamination:

```
+-----------------------------------------------------------------------------------------+
|                                LEAKAGE MITIGATION MATRIX                                |
+-----------------------+-----------------------------+-----------------------------------+
| Feature Dimension     | Conventional Vulnerability  | Zero-Leakage Protocol Implemented |
+-----------------------+-----------------------------+-----------------------------------+
| Hotel Target Encoding | Row's own label in mean     | Leave-One-Out (LOO) + Bayesian    |
| & Aspect Priors       | calculation (self-leak)     | Shrinkage (K = 2.0)               |
+-----------------------+-----------------------------+-----------------------------------+
| User Review History   | Future reviews included in  | Strict Temporal Ordering:         |
|                       | past user aggregates        | date(past) < date(target) only    |
+-----------------------+-----------------------------+-----------------------------------+
| Target Hotel in Hist  | User rated same hotel twice | Same-Hotel Exclusion:             |
|                       | creating cyclic target leak | hotel_id(past) != hotel_id(target)|
+-----------------------+-----------------------------+-----------------------------------+
| Test / Val Evaluation | Global statistics include   | Strict Train Pool Statistics:     |
|                       | test/val rows               | Computed exclusively on train_pool|
+-----------------------------------------------------------------------------------------+
```

#### Mathematical Formulation of Leave-One-Out Bayesian Priors:
Given hotel index $h \in \{1, \dots, N_h\}$, target label $y_i$, global mean $\mu_g$, shrinkage constant $K = 2.0$, and in-pool indicator $\mathbb{I}_{in\_pool} \in \{0, 1\}$:

$$\mu_i^{LOO} = \frac{\sum_{j \in \mathcal{H}_h} y_j - \mathbb{I}_{in\_pool} \cdot y_i + K \cdot \mu_g}{|\mathcal{H}_h| - \mathbb{I}_{in\_pool} + K}$$

For the 7 aspect priors $a \in \{1, \dots, 7\}$ (value, rooms, location, cleanliness, front desk, service, business):

$$\mathbf{p}_{i, a}^{LOO} = \frac{\sum_{j \in \mathcal{H}_h} \mathbf{A}_{j, a} \cdot \mathbf{v}_{j, a} - \mathbb{I}_{in\_pool} \cdot (\mathbf{A}_{i, a} \cdot \mathbf{v}_{i, a}) + K \cdot \bar{\mathbf{A}}_a^{global}}{\sum_{j \in \mathcal{H}_h} \mathbf{v}_{j, a} - \mathbb{I}_{in\_pool} \cdot \mathbf{v}_{i, a} + K}$$

where $\mathbf{v}_{j, a} = \mathbb{I}(\mathbf{A}_{j, a} > 0)$ indicates valid aspect availability.

---

### 3. End-to-End Pipeline Architecture (Mermaid)

#### 3.1. Unified Full Pipeline Architecture

```mermaid
flowchart TD
    %% ------------------------------------------------------------------------
    %% STAGE 1: RAW INGESTION & DATA HYGIENE
    %% ------------------------------------------------------------------------
    subgraph S1["Stage 1: Raw Ingestion & Leak-Free Feature Context"]
        direction TB
        RAW_TR["train_temporal.parquet (197k rows)"] --> FILT["Filter: Rating >= 1.0 & Exclude 'showReview' & Len >= 100 chars"]
        FILT --> CLEAN_TR["160,249 Clean Train Reviews"]
        
        CLEAN_TR --> FC["FeatureContext (Train Pool Only)"]
        
        subgraph S1_SUB["Bayesian Priors (Shrinkage K=2.0)"]
            FC --> GMU["Global Mean Prior: gmu = y.mean(), gasp[7] = 3.5"]
            FC --> LOO_H["Leave-One-Out Hotel Prior: mu_i = (ysum - y_i + K*gmu) / (cnt - 1 + K)"]
            FC --> LOO_A["Leave-One-Out Aspect Prior: asp_i = (asum - asp_i + K*gasp) / (acnt - 1 + K)"]
        end
        
        subgraph S1_HIST["Strict Causal Temporal History"]
            CLEAN_TR --> U_HIST["Per-User Review Sequence sorted by date"]
            U_HIST --> HIST_FILTER["Filter: date < current_date AND hotel_id != current_hotel"]
            HIST_FILTER --> HIST_SLICER["Take latest M=10 reviews"]
            HIST_SLICER --> HIST_FEATS["History Tensor [B, 10, 9]:<br/>7 Aspect Residuals: aa - asp_full<br/>1 Overall Deviation: yy - mu_full<br/>1 Item Cosine Sim: sim(h_i, h_j)"]
        end
        
        subgraph S1_CF["Collaborative Filtering Signal"]
            HIST_FEATS --> CF_SIG["cf_sig [B, 3]:<br/>1. CF Point Pred: mu + sum(sim*dev)/sum(|sim|)<br/>2. Max Neighbor Similarity<br/>3. Mean Neighbor Similarity"]
        end
    end

    %% ------------------------------------------------------------------------
    %% STAGE 2: LOW-LEVEL EMBEDDINGS & PROJECTIONS
    %% ------------------------------------------------------------------------
    subgraph S2["Stage 2: Low-Level Embeddings & Encodings"]
        direction TB
        
        subgraph E_TEXT["Text Processing & ModernBERT"]
            RAW_TXT["Full Review Text"] --> TOK["ModernBERT Tokenizer"]
            TOK --> TRUNC["Head+Tail Truncation (Head 384 + Tail 128 = 512 tokens)"]
            TRUNC --> BERT_ENC["ModernBERT Encoder (421M Params, 1024-dim)"]
            BERT_ENC --> POOL["Masked Mean Pooling [B, 1024]"]
            POOL --> B_PROJ["bert_proj: Linear(1024, 64) -> LayerNorm(64) -> GELU()"]
            B_PROJ --> T_REP["text_rep [B, 64]"]
        end
        
        subgraph E_LIFTER["RatingLifter (Harmonic Manifold)"]
            R_IN["Scalar Rating r in [1, 5]"] --> RBF["16 Gaussian RBF Centers: exp(-0.5 * ((r - c_k)/sigma)^2)"]
            R_IN --> FOURIER["8 Fourier Harmonics: sin(r * k*pi/4), cos(r * k*pi/4)"]
            R_IN --> R_CAT["Concat [r, RBF_16, sin_8, cos_8] -> dim 33"]
            R_CAT --> L_MLP["MLP: Linear(33, 64) -> LayerNorm(64) -> GELU() -> Linear(64, 64)"]
            L_MLP --> LIFTED["Rating Vector [B, 64]"]
        end

        subgraph E_TAB["Tabular & Item Embeddings"]
            H_ID["Hotel ID"] --> H_EMB["hotel_emb: nn.Embedding(num_hotels, 32)"]
            H_ID --> H_BIAS["hotel_bias: nn.Embedding(num_hotels, 1)"]
            
            C_ID["City / Location"] --> C_EMB["city_emb: nn.Embedding(num_cities, 16)"]
            PRICE["Log Price & City Median Ratio"] --> P_MLP["price_feat_mlp: Linear(2, 16) -> GELU()"]
            TEMP["Sin/Cos Month, DOY, Year Ratio"] --> T_MLP["temp_mlp: Linear(5, 16) -> GELU()"]
            
            C_EMB & P_MLP & T_MLP --> PERS_CAT["Concat [16 + 16 + 16 = 48]"]
            PERS_CAT --> PERS_MLP["persona_mlp: Linear(48, 64) -> LayerNorm(64) -> GELU()"]
        end
        
        subgraph E_GRAPH["i-NHSM Item Graph Aggregation"]
            H_ID --> GRAPH_LOOKUP["Graph Lookup: Top-10 Neighbors & Weights from inhsm_similarity_matrix.pt"]
            GRAPH_LOOKUP --> NBR_EMBS["Gather Neighbor Embeddings [B, 10, 32]"]
            NBR_EMBS --> NBR_W_SUM["Weighted Sum over 10 Neighbors: sum(w_k * e_k) [B, 32]"]
            NBR_W_SUM --> NBR_PROJ["nbr_proj: Linear(32, 64) -> LayerNorm(64) -> GELU() -> Linear(64, 64)"]
            NBR_PROJ --> NBR_REP["nbr_rep [B, 64]"]
        end
    end

    %% ------------------------------------------------------------------------
    %% STAGE 3: INTERACTION BRANCHES
    %% ------------------------------------------------------------------------
    subgraph S3["Stage 3: Feature Interaction Branches"]
        direction TB
        
        subgraph B_ASP["Aspect Cross-Attention Branch"]
            LOO_A --> LIFT_ASP["Lifter applied to 7 Hotel Aspect Priors [B, 7, 64]"]
            ASP_ID["aspect_id_emb: Learned Parameter [7, 64]"] --> ADD_ID["asp_lifted + aspect_id_emb (Breaks Permutation Symmetry)"]
            LIFT_ASP --> ADD_ID
            ADD_ID --> MHA["MultiheadAttention(d=64, heads=4)"]
            ADD_ID & MHA --> RES_NORM["Residual + LayerNorm(64)"]
            RES_NORM --> ASP_MEAN["Mean Pool across 7 Aspects [B, 64]"]
            ASP_MEAN --> ASP_POOL["aspect_pool: Linear(64, 64) -> LayerNorm(64) -> GELU()"]
        end
        
        subgraph B_HOTEL["Hotel Representation Fusion"]
            H_EMB & H_BIAS & ASP_POOL --> H_COMB["Concat [h_emb(32), h_bias(1), price_proj(16), asp_pooled(64)] = dim 113"]
            H_COMB --> H_MLP["hotel_mlp: Linear(113, 64) -> LayerNorm -> GELU -> Linear(64, 64)"]
            H_MLP --> H_REP["h_rep [B, 64]"]
        end
        
        subgraph B_USER["User Attention & History Aggregation"]
            HIST_FEATS --> U_HIST_MLP["user_hist_mlp: Linear(9, 64) -> LayerNorm -> GELU -> Linear(64, 64) [B, 10, 64]"]
            U_QUERY["user_query: Learned Parameter [64]"] --> ATTN_SCORES["Scaled Dot-Product Attention + hist_mask"]
            U_HIST_MLP --> ATTN_SCORES
            ATTN_SCORES --> U_ATTN_W["Softmax Attention Weights [B, 10]"]
            U_ATTN_W & U_HIST_MLP --> U_AGG["Weighted Sum: agg_hist [B, 64]"]
            U_AGG --> COLD_DROP["Simulate Cold-Start (50% Dropout during training)"]
            PERS_MLP & COLD_DROP --> U_FINAL["u_rep = persona + agg_hist [B, 64]"]
        end
        
        subgraph B_KAN["Spline Kolmogorov-Arnold Network (KAN)"]
            LOO_A --> KAN_RESCALE["Rescale inputs [1, 5] -> [-1, 1]"]
            KAN_RESCALE --> KAN_BASE["Base Path: SiLU(x) @ base_weight [B, 16]"]
            KAN_RESCALE --> KAN_SPLINE["Spline Path: 8 Gaussian RBFs over [-1, 1] @ spline_weight [B, 16]"]
            KAN_BASE & KAN_SPLINE --> K_REP["k_rep = base_out + spline_out [B, 16]"]
        end

        CF_SIG --> CF_PROJ["cf_signal_proj: Linear(3, 16) -> GELU -> Linear(16, 64)"]
        CF_PROJ --> CF_S_REP["cf_s_rep [B, 64]"]
    end

    %% ------------------------------------------------------------------------
    %% STAGE 4: FACTORIZATION & CORE FUSION
    %% ------------------------------------------------------------------------
    subgraph S4["Stage 4: Factorization Machine & Core Fusion"]
        direction TB
        
        subgraph PFM_BLOCK["Pairwise Factorization Machine (PFM) across 6 Fields"]
            U_FINAL --> V_U["u_field: Linear(64, 16)"]
            H_REP --> V_H["h_field: Linear(64, 16)"]
            NBR_REP --> V_CF["cf_field: Linear(64, 16)"]
            T_REP --> V_T["t_field: Linear(64, 16)"]
            K_REP --> V_K["k_field: Linear(16, 16)"]
            CF_S_REP --> V_S["s_field: Linear(64, 16)"]
            
            V_U & V_H & V_CF & V_T & V_K & V_S --> STACK_F["Stack 6 Field Vectors: V in R^[B, 6, 16]"]
            STACK_F --> PFM_CALC["PFM Formula: 0.5 * ( (sum V)^2 - sum(V^2) )"]
            PFM_CALC --> PFM_OUT["pfm_out [B, 16]"]
        end
        
        subgraph FUSION_BLOCK["Deep Latent Fusion"]
            PFM_OUT & H_BIAS & U_FINAL & H_REP & T_REP & CF_S_REP & NBR_REP --> FUSE_CAT["Concat [16 + 1 + 64*5 = 337]"]
            FUSE_CAT --> FUSE_MLP["fusion MLP:<br/>Linear(337, 128) -> LayerNorm(128) -> GELU()<br/>Linear(128, 64) -> LayerNorm(64)"]
            FUSE_MLP --> FUSED["fused representation [B, 64]"]
        end
    end

    %% ------------------------------------------------------------------------
    %% STAGE 5: HEADS, GATING & STRICTLY PROPER LOSSES
    %% ------------------------------------------------------------------------
    subgraph S5["Stage 5: Dual Hurdle Gating & Strictly Proper Losses"]
        direction TB
        
        subgraph HURDLE_GATE["Hurdle Gate (Disaster / Dissatisfaction)"]
            FUSED --> H_GATE_MLP["hurdle_gate: Linear(64, 32) -> GELU -> Linear(32, 1)"]
            H_GATE_MLP --> H_LOGIT["hurdle_logit in R^B"]
            H_LOGIT --> P_LOW["p_low = sigmoid(hurdle_logit) = P(rating <= 2.0)"]
        end
        
        subgraph STAR_ANCHORS["Learned Star Anchors & Manifold Cosine Softmax"]
            FUSED --> R_Q_PROJ["rating_query_proj: Linear(64, 64) -> LayerNorm -> GELU -> Linear(64, 64)"]
            R_Q_PROJ --> Z_VEC["Normalized Query z in R^[B, 64]"]
            
            STARS["Star Values [1.0, 2.0, 3.0, 4.0, 5.0]"] --> LIFT_STARS["RatingLifter(stars) -> Normalized Anchors A in R^[5, 64]"]
            
            Z_VEC & LIFT_STARS --> COS_SIM["Cosine Logits = (z @ A.t()) / temperature (tau)"]
            COS_SIM --> SOFTMAX_SPLIT["Sub-group Softmax:<br/>Low group: Softmax(logits[:, 0:2]) in R^2<br/>High group: Softmax(logits[:, 2:5]) in R^3"]
        end
        
        P_LOW & SOFTMAX_SPLIT --> PROBS_5["probs_5 [B, 5] = [<br/>  p_low * softmax(logits_low),<br/>  (1 - p_low) * softmax(logits_high)<br/>]"]
        
        subgraph POINT_PREDS["Bayes-Optimal Point Predictions"]
            PROBS_5 --> P_MED["Discrete Median (MAE-Optimal):<br/>argmax(cumsum(probs_5) >= 0.5) + 1.0"]
            PROBS_5 --> P_EV["Expected Value (RMSE-Optimal):<br/>sum(stars * probs_5)"]
        end
        
        subgraph AUX_HEAD["Auxiliary Head"]
            FUSED --> ASP_CLS["aspect_classifier: Linear(64, 32) -> GELU -> Linear(32, 35)"]
            ASP_CLS --> ASP_LOGITS["aspect_logits [B, 7, 5]"]
        end
        
        subgraph LOSS_FORMULA["Strictly Proper Multi-Objective Loss"]
            PROBS_5 --> NLL["NLL Loss: -log(probs_5[y_true])"]
            PROBS_5 --> RPS["Ranked Probability Score (RPS):<br/>0.25 * sum((CDF_pred - CDF_true)^2)"]
            H_LOGIT --> GATE_BCE["Hurdle BCE Loss: BCE(hurdle_logit, y <= 2.0)"]
            ASP_LOGITS --> ASP_CE["Masked Aspect Cross-Entropy: sum(valid * CE) / sum(valid)"]
            
            NLL & RPS & GATE_BCE & ASP_CE --> TOTAL_LOSS["Total Loss = NLL + RPS + 0.5 * GATE_BCE + 0.3 * ASP_CE"]
        end
    end
```

---

#### 3.2. Stage 1 Architecture: Raw Ingestion & Leak-Free Feature Context

```mermaid
flowchart TD
    RAW_TR["train_temporal.parquet (197k rows)"] --> FILT["Filter: Rating >= 1.0 & Exclude 'showReview' & Len >= 100 chars"]
    FILT --> CLEAN_TR["160,249 Clean Train Reviews"]
    
    CLEAN_TR --> FC["FeatureContext (Train Pool Only)"]
    
    subgraph S1_PRIORS["Bayesian Priors (Shrinkage K=2.0)"]
        FC --> GMU["Global Priors: gmu = y.mean(), gasp[7] = 3.5"]
        FC --> LOO_H["Leave-One-Out Hotel Prior: mu_i = (ysum - y_i + K*gmu) / (cnt - 1 + K)"]
        FC --> LOO_A["Leave-One-Out Aspect Prior: asp_i = (asum - asp_i + K*gasp) / (acnt - 1 + K)"]
    end
    
    subgraph S1_HIST["Strict Causal Temporal History"]
        CLEAN_TR --> U_SEQ["Per-User Review Sequence sorted by date"]
        U_SEQ --> H_COND["Condition: date_past < date_current AND hotel_past != hotel_current"]
        H_COND --> H_SLICE["Extract Latest M=10 Reviews"]
        H_SLICE --> H_TENSOR["History Tensor [B, 10, 9]:<br/>7 Aspect Residuals: aa - asp_full<br/>1 Rating Deviation: yy - mu_full<br/>1 Item Cosine Sim: sim(h_i, h_j)"]
    end
    
    subgraph S1_CF["Collaborative Filtering Signal"]
        H_TENSOR --> CF_CALC["CF Formula: pred = mu + sum(sim*dev) / sum(|sim|)"]
        CF_CALC --> CF_SIG["cf_sig Tensor [B, 3]:<br/>[Point Pred, Max Sim, Mean Sim]"]
    end
```

---

#### 3.3. Stage 2 Architecture: Low-Level Embeddings & Multi-Modal Encoders

```mermaid
flowchart TD
    subgraph E_TEXT["Text Processing & ModernBERT"]
        direction TB
        RAW_TXT["Full Review Text"] --> TOK["ModernBERT Tokenizer"]
        TOK --> TRUNC["Head+Tail Slicing: Head 384 + Tail 128 = 512 tokens"]
        TRUNC --> M_BERT["ModernBERT Encoder: 421M Parameters, 1024-dim"]
        M_BERT --> POOL["Masked Mean Pooling across active tokens [B, 1024]"]
        POOL --> B_PROJ["bert_proj: Linear(1024, 64) -> LayerNorm(64) -> GELU()"]
        B_PROJ --> T_REP["text_rep [B, 64]"]
    end
    
    subgraph E_LIFTER["RatingLifter (Harmonic Manifold Projection)"]
        direction TB
        R_IN["Scalar Rating r in [1, 5]"] --> RBF["16 Gaussian RBF Kernels: exp(-0.5 * ((r - c_k)/sigma)^2) [B, 16]"]
        R_IN --> FOURIER["8 Fourier Harmonics: sin(r * k*pi/4), cos(r * k*pi/4) [B, 16]"]
        R_IN & RBF & FOURIER --> CAT_LIFT["Concat [r, RBF_16, Fourier_16] -> [B, 33]"]
        CAT_LIFT --> MLP_LIFT["Lifter MLP: Linear(33, 64) -> LN -> GELU -> Linear(64, 64)"]
        MLP_LIFT --> LIFT_OUT["Continuous Rating Vector [B, 64]"]
    end

    subgraph E_TAB["Tabular, Item & Temporal Encodings"]
        direction TB
        H_ID["Hotel ID"] --> H_EMB["hotel_emb: nn.Embedding(num_hotels, 32) -> [B, 32]"]
        H_ID --> H_BIAS["hotel_bias: nn.Embedding(num_hotels, 1) -> [B, 1]"]
        
        C_ID["City / Location"] --> C_EMB["city_emb: nn.Embedding(num_cities, 16) -> [B, 16]"]
        PRICE["Price & City Median Ratio"] --> P_MLP["price_feat_mlp: Linear(2, 16) -> GELU() -> [B, 16]"]
        TIME["Sin/Cos Month, DOY, Year Ratio"] --> T_MLP["temp_mlp: Linear(5, 16) -> GELU() -> [B, 16]"]
        
        C_EMB & P_MLP & T_MLP --> CAT_PERS["Concat [16 + 16 + 16 = 48]"]
        CAT_PERS --> PERS_MLP["persona_mlp: Linear(48, 64) -> LayerNorm(64) -> GELU() -> [B, 64]"]
    end
    
    subgraph E_GRAPH["i-NHSM Item Graph Neighborhood"]
        direction TB
        H_ID --> G_LOOKUP["Graph Lookup: inhsm_neighborhood_graph.pt"]
        G_LOOKUP --> G_IDX["topk_indices [B, 10] & topk_weights [B, 10]"]
        G_IDX --> G_EMB["Gather Neighbor Embeddings: hotel_emb(neighbors) [B, 10, 32]"]
        G_EMB --> G_WSUM["Weighted Sum over 10 Neighbors: sum(w_k * e_k) [B, 32]"]
        G_WSUM --> N_PROJ["nbr_proj: Linear(32, 64) -> LN -> GELU -> Linear(64, 64)"]
        N_PROJ --> NBR_REP["nbr_rep [B, 64]"]
    end
```

---

#### 3.4. Stage 3 Architecture: Feature Interaction Branches

```mermaid
flowchart TD
    subgraph B_ASP["Aspect Attention Branch"]
        direction TB
        ASP_PRIOR["7 Aspect Priors [B, 7]"] --> LIFT_A["RatingLifter(priors) -> [B, 7, 64]"]
        ASP_ID_E["Learned aspect_id_emb [7, 64]"] --> ADD_ID["asp_lifted + aspect_id_emb (Breaks Permutation Symmetry) [B, 7, 64]"]
        LIFT_A --> ADD_ID
        ADD_ID --> MHA["MultiheadAttention(d=64, heads=4) -> [B, 7, 64]"]
        ADD_ID & MHA --> RES_A["Residual Connection + LayerNorm(64) [B, 7, 64]"]
        RES_A --> MEAN_A["Mean Pool across 7 Aspects [B, 64]"]
        MEAN_A --> POOL_A["aspect_pool: Linear(64, 64) -> LayerNorm(64) -> GELU()"]
        POOL_A --> ASP_OUT["asp_pooled [B, 64]"]
    end
    
    subgraph B_HOTEL["Hotel Representation Tower"]
        direction TB
        H_EMB_IN["hotel_emb [B, 32]"] & H_BIAS_IN["hotel_bias [B, 1]"] & P_PROJ["price_proj(price) [B, 16]"] & ASP_OUT --> CAT_H["Concat [32 + 1 + 16 + 64 = 113] [B, 113]"]
        CAT_H --> H_MLP["hotel_mlp: Linear(113, 64) -> LN -> GELU -> Linear(64, 64)"]
        H_MLP --> H_REP["h_rep [B, 64]"]
    end
    
    subgraph B_USER["User Attention & History Aggregation"]
        direction TB
        HIST_IN["History Tensor [B, 10, 9]"] --> U_H_MLP["user_hist_mlp: Linear(9, 64) -> LN -> GELU -> Linear(64, 64) [B, 10, 64]"]
        U_QUERY["Learned user_query [64]"] & HIST_MASK["hist_mask [B, 10]"] --> U_ATTN["Scaled Dot-Product Attention: (reps @ query) / sqrt(64)"]
        U_H_MLP --> U_ATTN
        U_ATTN --> U_WEIGHTS["Softmax Attention Weights [B, 10]"]
        U_WEIGHTS & U_H_MLP --> U_WSUM["Weighted Sum: agg_hist [B, 64]"]
        U_WSUM --> U_DROP["Cold-Start Dropout: 50% random zeroing during train"]
        PERS_IN["persona [B, 64]"] & U_DROP --> U_COMB["u_rep = persona + agg_hist [B, 64]"]
    end
    
    subgraph B_KAN["Rescaled Spline KAN Branch"]
        direction TB
        ASP_IN["7 Aspect Priors [B, 7]"] --> KAN_NORM["Rescale [1, 5] to [-1, 1]: (x - 3.0) / 2.0"]
        KAN_NORM --> KAN_B["Base Path: SiLU(x) @ base_weight -> [B, 16]"]
        KAN_NORM --> KAN_S["Spline Path: 8 Gaussian RBFs over [-1, 1] @ spline_weight -> [B, 16]"]
        KAN_B & KAN_S --> KAN_SUM["k_rep = base_out + spline_out [B, 16]"]
    end

    CF_IN["cf_sig [B, 3]"] --> CF_PROJ["cf_signal_proj: Linear(3, 16) -> GELU -> Linear(16, 64)"]
    CF_PROJ --> CF_OUT["cf_s_rep [B, 64]"]
```

---

#### 3.5. Stage 4 Architecture: Pairwise Factorization Machine (PFM) & Deep Fusion

```mermaid
flowchart TD
    subgraph PFM_PROJ["Field Subspace Projections (Mapping to K=16)"]
        U_IN["u_rep [B, 64]"] --> P_U["u_field: Linear(64, 16) -> v_u [B, 16]"]
        H_IN["h_rep [B, 64]"] --> P_H["h_field: Linear(64, 16) -> v_h [B, 16]"]
        NBR_IN["nbr_rep [B, 64]"] --> P_CF["cf_field: Linear(64, 16) -> v_cf [B, 16]"]
        TEXT_IN["text_rep [B, 64]"] --> P_T["t_field: Linear(64, 16) -> v_t [B, 16]"]
        KAN_IN["k_rep [B, 16]"] --> P_K["k_field: Linear(16, 16) -> v_k [B, 16]"]
        CF_IN["cf_s_rep [B, 64]"] --> P_S["s_field: Linear(64, 16) -> v_s [B, 16]"]
    end
    
    subgraph PFM_VECTOR["Vectorized Pairwise Interaction (15 Pairs)"]
        P_U & P_H & P_CF & P_T & P_K & P_S --> STACK_V["Stack 6 Fields: V in R^[B, 6, 16]"]
        STACK_V --> SUM_SQ["(sum_f V_f)^2 in R^[B, 16]"]
        STACK_V --> SQ_SUM["sum_f (V_f^2) in R^[B, 16]"]
        SUM_SQ & SQ_SUM --> PFM_DIFF["0.5 * ( (sum V)^2 - sum(V^2) )"]
        PFM_DIFF --> PFM_RES["pfm_out [B, 16]"]
    end
    
    subgraph DEEP_FUSION["Deep Latent Fusion MLP"]
        PFM_RES & H_BIAS_IN["hotel_bias [B, 1]"] & U_IN & H_IN & TEXT_IN & CF_IN & NBR_IN --> CAT_ALL["Concat [16 + 1 + 64*5 = 337] [B, 337]"]
        CAT_ALL --> F_L1["Linear(337, 128) -> LayerNorm(128) -> GELU()"]
        F_L1 --> F_L2["Linear(128, 64) -> LayerNorm(64)"]
        F_L2 --> FUSED_OUT["fused Master Vector [B, 64]"]
    end
```

---

#### 3.6. Stage 5 Architecture: Dual Hurdle Gating, Star Anchors & Bayes-Optimal Loss

```mermaid
flowchart TD
    FUSED_IN["fused Master Vector [B, 64]"]
    
    subgraph H_GATE["Hurdle Gate (Disaster Detector)"]
        FUSED_IN --> HG_MLP["hurdle_gate: Linear(64, 32) -> GELU() -> Linear(32, 1)"]
        HG_MLP --> H_LOGIT["hurdle_logit in R^B"]
        H_LOGIT --> P_DIS["p_low = sigmoid(hurdle_logit) = P(rating <= 2.0) [B, 1]"]
    end
    
    subgraph S_ANCHOR["Star Anchor Manifold (Metric Cosine Retrieval)"]
        FUSED_IN --> Q_PROJ["rating_query_proj: Linear(64, 64) -> LN -> GELU -> Linear(64, 64)"]
        Q_PROJ --> Z_NORM["Normalized Query z = z / ||z||_2 [B, 64]"]
        
        STARS["Stars [1.0, 2.0, 3.0, 4.0, 5.0]"] --> LIFT_A["RatingLifter(stars) -> Anchors A in R^[5, 64]"]
        LIFT_A --> A_NORM["Normalized Anchors A = A / ||A||_2 [5, 64]"]
        
        Z_NORM & A_NORM --> COS_LOGITS["Scaled Cosine Logits: (z @ A.T) / tau in R^[B, 5]"]
        COS_LOGITS --> SOFT_SPLIT["Sub-group Softmax:<br/>Low Group: Softmax(logits[:, 0:2]) in R^[B, 2]<br/>High Group: Softmax(logits[:, 2:5]) in R^[B, 3]"]
    end
    
    subgraph P_COMPOSE["Hierarchical Mixture Composition"]
        P_DIS & SOFT_SPLIT --> PROBS_OUT["probs_5 [B, 5]:<br/>P(1..2) = p_low * Softmax(logits_low)<br/>P(3..5) = (1 - p_low) * Softmax(logits_high)"]
    end
    
    subgraph PREDICTIONS["Bayes-Optimal Point Predictions"]
        PROBS_OUT --> P_DISCRETE["Discrete Median (MAE-Optimal):<br/>argmin_m (cumsum(probs_5) >= 0.5) + 1.0 -> [B]"]
        PROBS_OUT --> P_EXPECTED["Expected Value (RMSE-Optimal):<br/>sum(s * P(s)) -> [B]"]
    end
    
    subgraph LOSSES["Strictly Proper Multi-Objective Loss Suite"]
        PROBS_OUT --> L_NLL["NLL Loss: -log(probs_5[y_true])"]
        PROBS_OUT --> L_RPS["Ranked Probability Score (RPS):<br/>0.25 * sum((CDF_pred - CDF_true)^2)"]
        H_LOGIT --> L_GATE["Hurdle BCE: BCEWithLogits(hurdle_logit, y <= 2.0)"]
        FUSED_IN --> ASP_HEAD["aspect_classifier(fused) -> aspect_logits [B, 7, 5]"]
        ASP_HEAD --> L_ASP["Masked Aspect CE: sum(valid * CE) / sum(valid)"]
        
        L_NLL & L_RPS & L_GATE & L_ASP --> TOTAL_L["Total Loss = NLL + RPS + 0.5*Gate_BCE + 0.3*Aspect_CE"]
    end
```

### 4. Low-Level Embedding & Encoder Engineering

#### 4.1. ModernBERT Text Representation & Dynamic Batching
* **Encoder Backbone:** ModernBERT-Large (421M parameters, hidden state $D = 1024$ or 768).
* **Head+Tail Token Slicing:** Long reviews $> 512$ tokens are not abruptly truncated at 400 characters. Instead, tokens are preserved via a head-tail split:
  $$\text{Tokens} = \mathbf{T}_{0 : 384} \mathbin{\Vert} \mathbf{T}_{-128 :}$$
  This preserves both the initial context setting and the concluding verdict / overall sentiment.
* **Masked Mean Pooling:** For token hidden states $\mathbf{H} \in \mathbb{R}^{B \times L \times D}$ and binary attention mask $\mathbf{M} \in \{0, 1\}^{B \times L \times 1}$:
  $$\mathbf{h}_{pooled} = \frac{\sum_{t=1}^L \mathbf{H}_t \odot \mathbf{M}_t}{\sum_{t=1}^L \mathbf{M}_t + \epsilon} \in \mathbb{R}^{B \times D}$$
* **Linear Projection:**
  $$\mathbf{t}_{rep} = \text{GELU}\left(\text{LayerNorm}\left(\mathbf{W}_{bert} \mathbf{h}_{pooled} + \mathbf{b}_{bert}\right)\right) \in \mathbb{R}^{B \times 64}$$

#### 4.2. Continuous Rating Lifter (RBF + Harmonic Fourier Manifold)
A continuous scalar rating $r \in [1.0, 5.0]$ is projected into a 64-dimensional metric manifold using a hybrid local/global expansion:
* **Local Kernel Expansion (16 Gaussian RBFs):**
  Centroids $c_k \in \text{linspace}(1.0, 5.0, 16)$, learned bandwith $\sigma \in \mathbb{R}^+$:
  $$\phi_k^{RBF}(r) = \exp\left(-\frac{1}{2} \left(\frac{r - c_k}{\max(\sigma, 0.05)}\right)^2\right), \quad k \in \{1, \dots, 16\}$$
* **Global Harmonic Expansion (8 Fourier Frequencies):**
  Frequencies $\omega_k = k \cdot \frac{\pi}{4}$ for $k \in \{1, \dots, 8\}$:
  $$\phi_k^{Fourier}(r) = \left[\sin\left(\omega_k r\right), \cos\left(\omega_k r\right)\right], \quad k \in \{1, \dots, 8\}$$
* **Concatenation & Deep Projection:**
  $$\mathbf{x}_{lift} = \left[ r \mathbin{\Vert} \boldsymbol{\phi}^{RBF}(r) \mathbin{\Vert} \boldsymbol{\phi}^{Fourier}(r) \right] \in \mathbb{R}^{33}$$
  $$\text{RatingLifter}(r) = \mathbf{W}_2 \cdot \text{GELU}\left(\text{LayerNorm}\left(\mathbf{W}_1 \mathbf{x}_{lift} + \mathbf{b}_1\right)\right) + \mathbf{b}_2 \in \mathbb{R}^{64}$$

#### 4.3. Tabular, Price, & Sinusoidal Temporal Encodings
* **City Embedding:** $\mathbf{e}_{city} = \text{Embedding}(city\_idx) \in \mathbb{R}^{16}$.
* **Price Dynamics:** Log-price normalized by city median:
  $$\mathbf{x}_{price} = \left[ \log\left(\frac{p}{\max(med_{city}, 10.0)}\right), \log(p + 1.0) \right] \in \mathbb{R}^2 \xrightarrow{\text{MLP}} \mathbf{e}_{price} \in \mathbb{R}^{16}$$
* **Sinusoidal Temporal Projection:** Captures seasonal travel patterns without boundary discontinuities:
  $$\mathbf{x}_{temp} = \left[ \sin\left(\frac{2\pi m}{12}\right), \cos\left(\frac{2\pi m}{12}\right), \sin\left(\frac{2\pi doy}{365}\right), \cos\left(\frac{2\pi doy}{365}\right), \frac{\text{year} - 2001}{8} \right] \in \mathbb{R}^5 \xrightarrow{\text{MLP}} \mathbf{e}_{temp} \in \mathbb{R}^{16}$$
* **Persona Vector:** Concatenated $[\mathbf{e}_{city} \Vert \mathbf{e}_{price} \Vert \mathbf{e}_{temp}] \in \mathbb{R}^{48} \xrightarrow{\text{MLP}} \mathbf{u}_{persona} \in \mathbb{R}^{64}$.

#### 4.4. i-NHSM Collaborative Neighborhood Aggregation
Constructed from the precomputed collaborative item-item cosine similarity matrix:
$$\mathbf{e}_{nbr} = \sum_{k=1}^{10} w_{i, k} \cdot \mathbf{e}_{hotel}(topk\_idx_{i, k}) \in \mathbb{R}^{32}$$
$$\mathbf{nbr}_{rep} = \mathbf{W}_{nbr2} \cdot \text{GELU}\left(\text{LN}\left(\mathbf{W}_{nbr1} \mathbf{e}_{nbr}\right)\right) \in \mathbb{R}^{64}$$

---

### 5. Feature Interaction Branches

#### 5.1. Aspect Attention with Learned Aspect-ID Embeddings
Naive self-attention over the 7 aspect priors is permutation-invariant, blinding the model to the identity of each aspect (e.g. confusing 'cleanliness' with 'value').
* **Symmetry Breaking:** A learned parameter tensor $\mathbf{E}_{aspect\_id} \in \mathbb{R}^{7 \times 64}$ is added:
  $$\mathbf{X}_{asp} = \text{RatingLifter}(\mathbf{p}_{aspect}^{LOO}) + \mathbf{E}_{aspect\_id} \in \mathbb{R}^{B \times 7 \times 64}$$
* **Multihead Self-Attention:** 4 heads ($\text{head\_dim}=16$):
  $$\mathbf{A}_{asp} = \text{MultiheadAttention}(\mathbf{X}_{asp}, \mathbf{X}_{asp}, \mathbf{X}_{asp}) \in \mathbb{R}^{B \times 7 \times 64}$$
* **Residual & Pooling:**
  $$\mathbf{asp}_{pooled} = \text{MLP}\left(\frac{1}{7} \sum_{a=1}^7 \text{LayerNorm}(\mathbf{X}_{asp} + \mathbf{A}_{asp})_a\right) \in \mathbb{R}^{B \times 64}$$

#### 5.2. Causal User History Attention & Cold-Start Simulation
Given up to $M = 10$ past reviews, each encoded as a 9-dimensional vector:
$$\mathbf{h}_{u, m} = [\mathbf{a}_{residual} (7) \mathbin{\Vert} \text{dev}_{rating} (1) \mathbin{\Vert} \text{sim}_{hotel} (1)] \in \mathbb{R}^9$$
* **Query Attention:** User query vector $\mathbf{q}_u \in \mathbb{R}^{64}$ scores historical interactions:
  $$\alpha_m = \frac{\exp\left(\frac{1}{\sqrt{64}} \mathbf{q}_u^T \mathbf{W}_h \mathbf{h}_{u, m}\right) \cdot \mathbf{M}_{hist, m}}{\sum_{j=1}^M \exp\left(\frac{1}{\sqrt{64}} \mathbf{q}_u^T \mathbf{W}_h \mathbf{h}_{u, j}\right) \cdot \mathbf{M}_{hist, j} + \epsilon}$$
  $$\mathbf{agg}_{hist} = \sum_{m=1}^M \alpha_m \cdot \mathbf{W}_h \mathbf{h}_{u, m} \in \mathbb{R}^{64}$$
* **Cold-Start Simulation:** During training, $\mathbf{agg}_{hist}$ is randomly masked with $p = 0.5$ Bernoulli dropout, forcing $\mathbf{u}_{persona}$ to maintain robust cold-start predictive capability:
  $$\mathbf{u}_{rep} = \mathbf{u}_{persona} + \mathbf{agg}_{hist} \odot \mathbb{I}_{keep} \in \mathbb{R}^{64}$$

#### 5.3. Rescaled Spline Kolmogorov-Arnold Network (KAN)
Standard KAN architectures fail when input domains mismatch the knot grid. Inputs $\mathbf{x} \in \mathbb{R}^7$ are normalized from $[1.0, 5.0] \to [-1.0, 1.0]$:
$$\tilde{\mathbf{x}} = \frac{\mathbf{x} - 3.0}{2.0}$$
* **Base Path:** $\mathbf{y}_{base} = \mathbf{W}_{base} \cdot \text{SiLU}(\tilde{\mathbf{x}}) \in \mathbb{R}^{16}$.
* **B-Spline / RBF Path:** Grid knots $g_k \in \text{linspace}(-1.0, 1.0, 8)$, width $h = \frac{2}{7}$:
  $$B_k(\tilde{x}_i) = \exp\left(-\left(\frac{\tilde{x}_i - g_k}{h}\right)^2\right)$$
  $$\mathbf{y}_{spline} = \sum_{i=1}^7 \sum_{k=1}^8 \mathbf{C}_{o, i, k} \cdot B_k(\tilde{x}_i) \in \mathbb{R}^{16}$$
* **KAN Output:** $\mathbf{k}_{rep} = \mathbf{y}_{base} + \mathbf{y}_{spline} \in \mathbb{R}^{16}$.

#### 5.4. Pairwise Factorization Machine (PFM) across 6 Subspaces
Six heterogeneous representations are mapped to a shared interaction subspace ($K = 16$):
$$\mathbf{V} = \left[ \mathbf{v}_u, \mathbf{v}_h, \mathbf{v}_{nbr}, \mathbf{v}_{text}, \mathbf{v}_k, \mathbf{v}_{cf} \right] \in \mathbb{R}^{B \times 6 \times 16}$$
* **Vectorized Pairwise Interactions:** Computed in $\mathcal{O}(F \cdot K)$ complexity without explicit nested loops:
  $$\mathbf{pfm}_{out} = \frac{1}{2} \left[ \left(\sum_{f=1}^6 \mathbf{V}_f\right)^2 - \sum_{f=1}^6 \mathbf{V}_f^2 \right] \in \mathbb{R}^{B \times 16}$$

---

### 6. Hurdle Probability Gating & Star Anchor Manifold

#### 6.1. The Disaster / Dissatisfaction Hurdle Gate
Extreme negative experiences ($\le 2★$) exhibit distinct non-linear linguistic markers from minor rating variations between 3, 4, and 5 stars.
* **Hurdle Gate Model:**
  $$z_{hurdle} = \mathbf{W}_{h2} \cdot \text{GELU}(\mathbf{W}_{h1} \mathbf{fused}) \in \mathbb{R}^1$$
  $$p_{low} = \sigma(z_{hurdle}) = P(y \le 2.0)$$

#### 6.2. Star Anchor Metric Space & Cosine Softmax
Instead of projecting to unconstrained linear logits, predictions are formed by metric retrieval against learned representations of the rating scale itself:
* **Normalized Query:** $\mathbf{z}_{query} = \frac{\mathbf{W}_q \mathbf{fused}}{\|\mathbf{W}_q \mathbf{fused}\|_2} \in \mathbb{R}^{64}$.
* **Normalized Anchors:** 
  $$\mathbf{A}_s = \frac{\text{RatingLifter}(s)}{\|\text{RatingLifter}(s)\|_2} \in \mathbb{R}^{64}, \quad s \in \{1.0, 2.0, 3.0, 4.0, 5.0\}$$
* **Scaled Cosine Affinities:**
  $$\ell_s = \frac{\mathbf{z}_{query} \cdot \mathbf{A}_s^T}{\max(\tau, 0.05)}, \quad s \in \{1, 2, 3, 4, 5\}$$

#### 6.3. Hierarchical Probability Composition
Probabilities are composed via law of total probability conditional on the hurdle state:
$$P(y = s) = \begin{cases} 
p_{low} \cdot \frac{\exp(\ell_s)}{\sum_{j=1}^2 \exp(\ell_j)}, & s \in \{1, 2\} \\
(1.0 - p_{low}) \cdot \frac{\exp(\ell_s)}{\sum_{j=3}^5 \exp(\ell_j)}, & s \in \{3, 4, 5\} 
\end{cases}$$

---

### 7. Bayes-Optimal Inference & Strictly Proper Loss Formulation

#### 7.1. Discrete Median vs. Expected Value
For skewed distributions on ordinal discrete integers $\{1, 2, 3, 4, 5\}$:
* **MAE Minimizer:** The theoretical Bayes-optimal point prediction for $\ell_1$ loss $|y - \hat{y}|$ is the **discrete median**:
  $$\hat{y}_{med} = \min \left\{ m \in \{1, \dots, 5\} \;\Big|\; \sum_{s=1}^m P(y = s) \ge 0.5 \right\}$$
* **RMSE Minimizer:** The Bayes-optimal point prediction for $\ell_2$ loss $(y - \hat{y})^2$ is the **expected value**:
  $$\hat{y}_{ev} = \sum_{s=1}^5 s \cdot P(y = s)$$

#### 7.2. Strictly Proper Multi-Objective Loss Suite
Arbitrary L1 regularization on expected values distorts probability calibration. Every loss component in this pipeline is strictly proper:
1. **Multinomial Negative Log-Likelihood (NLL):**
   $$\mathcal{L}_{NLL} = -\log P(y = y_{true})$$
2. **Ranked Probability Score (RPS):** Strictly proper scoring rule for ordinal outcomes measuring cumulative distribution error:
   $$\mathcal{L}_{RPS} = \frac{1}{4} \sum_{k=1}^4 \left( \sum_{s=1}^k P(y = s) - \mathbb{I}(y_{true} \le k) \right)^2$$
3. **Hurdle Gate BCE:**
   $$\mathcal{L}_{gate} = \text{BCEWithLogits}(z_{hurdle}, \mathbb{I}(y_{true} \le 2.0))$$
4. **Masked Aspect Auxiliary Cross-Entropy:**
   $$\mathcal{L}_{asp} = \frac{\sum_{a=1}^7 \mathbf{v}_a \cdot \text{CE}(\hat{\mathbf{a}}_a, a_a)}{\sum_{a=1}^7 \mathbf{v}_a + \epsilon}$$
5. **Total Joint Loss:**
   $$\mathcal{L}_{total} = \mathcal{L}_{NLL} + \mathcal{L}_{RPS} + 0.5 \cdot \mathcal{L}_{gate} + 0.3 \cdot \mathcal{L}_{asp}$$

---

### 8. Empirical Results & Production Benchmarks on NVIDIA L40S

#### 8.1. Subsample (30k) vs. Full Dataset (160k) Convergence Log

Exact verified metrics from [`history_30k.json`](history_30k.json) and [`history_full_sample.json`](history_full_sample.json) (L40S 48GB BF16 mixed precision):

| Epoch | Training Split | Train Loss | Val NLL (↓) | Val MAE Median (↓) | Val MAE EV (↓) | Epoch Time | Status |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **01** | 30,000 Subsample | `1.2894` | `0.6230` | `0.2650★` | `0.3410★` | `370.4s` (~6.2m) | Best Subsample Val NLL |
| **02** | 30,000 Subsample | `0.9804` | `0.6335` | `0.2747★` | `0.3468★` | `370.4s` (~6.2m) | Mild Drift |
| **03** | 30,000 Subsample | `0.7659` | `0.6936` | `0.2800★` | `0.3298★` | `369.5s` (~6.2m) | Overfitting Emerging |
| **04** | 30,000 Subsample | `0.5533` | `0.8713` | `0.2983★` | `0.3278★` | `369.7s` (~6.2m) | Calibration Overfit |
| **01** | **160,249 Full Corpus** | `1.1114` | **`0.5943`** | **`0.2661★`** | `0.3416★` | `1738.4s` (~29.0m) | **All-Time Best (`best_val.pt`)** |
| **02** | **160,249 Full Corpus** | `0.8956` | `0.6101` | `0.2808★` | `0.3376★` | `1738.0s` (~29.0m) | Well-Calibrated |
| **03** | **160,249 Full Corpus** | `0.6739` | `0.6914` | `0.2707★` | `0.3070★` | `1737.7s` (~29.0m) | EV Error Drops Sharply |
| **04** | **160,249 Full Corpus** | `0.4411` | `1.0049` | `0.2865★` | **`0.2963★`** | `1737.6s` (~29.0m) | Lowest EV MAE; NLL Overfit |

#### 8.2. Key Empirical Findings
* **Best Calibrated Checkpoint (`best_val.pt`):** Epoch 1 on the full 160,249 clean training corpus achieves an all-time best Validation NLL of **`0.5943`** and Validation Discrete Median MAE of **`0.2661★`**.
* **Continuous Expected-Value Accuracy:** Validation Expected Value MAE improves monotonically across epochs, dropping from `0.3416★` (Epoch 1) down to **`0.2963★`** (Epoch 4), reflecting sharper continuous expectation estimates even as 421M-parameter fine-tuning starts overfitting tail probabilities in later epochs.
* **Calibration-vs-Sharpness Tradeoff:** Because `lightning_laya_kan_pfm_v2.py` checkpoints strictly by lowest `val_nll`, early-stopping checkpoint selection naturally preserves the well-calibrated Epoch 1 distribution (`0.5943` NLL) before probability calibration drifts (`1.0049` at Epoch 4).
* **Baseline Context:** Compared against the legacy pre-ModernBERT CAMC-Net test run (`0.8110★` MAE in [`evaluation_results.json`](evaluation_results.json)) and Nassar et al., *Knowledge-Based Systems* 2020 (`0.7552★` Test MAE on the filtered 81k subset), the validation error on the leak-free temporal split drops below **`0.30★`**. *(Held-out test-set inference from `best_val.pt` can be run in a single evaluation pass using the checkpoint uploaded in GitHub Releases.)*
