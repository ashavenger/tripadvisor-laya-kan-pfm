# System Architecture: Context-Aware Multi-Criteria Attention Network (CAMC-Net)

**Target Task:** Multi-Criteria Collaborative Filtering and Top-$K$ Recommendation  
**Dataset:** TripAdvisor Multi-Criteria Dataset (246,399 Records, 148,467 Users, 1,850 Hotels)  
**Baseline to Surpass:** Nassar et al., *Knowledge-Based Systems*, 2020 (Decoupled 2-Stage DNN)  
**Text Foundation Model:** `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional dense semantic vectors)

---

## 1. High-Level Architectural Flowchart

```
┌──────────────────────────────────────────────┐       ┌──────────────────────────────────────────────┐
│                  USER TOWER                  │       │                 HOTEL TOWER                  │
├──────────────────────────────────────────────┤       ├──────────────────────────────────────────────┤
│ 1. Collaborative User Embedding (v_u ∈ R⁶⁴)  │       │ 1. Collaborative Hotel Embedding (v_i ∈ R⁶⁴) │
│ 2. Dense Projection: Linear(64, 128) + ReLU  │       │ 2. Continuous Log-Price Projection (e_p∈R¹⁶) │
│ 3. User Representation: u* ∈ R¹²⁸            │       │ 3. Dense Transformer Embeddings (e_t ∈ R³⁸⁴) │
│ 4. Aspect Priority Query: q_u = W_q u* ∈ R¹⁶ │       │ 4. Hotel Representation: i* ∈ R¹²⁸           │
└──────────────────────┬───────────────────────┘       └──────────────────────┬───────────────────────┘
                       │                                                      │
                       └──────────────────────┬───────────────────────────────┘
                                              ▼
                        [7-Aspect Multi-Head Subspaces (16-d each)]
                        u_k* = W_{u,k} u*    |    i_k* = W_{i,k} i*
                        Score: r̂_k = Sigmoid(⟨u_k*, i_k*⟩ + b_k) × 4.0 + 1.0
                                              │
                    ┌─────────────────────────┴─────────────────────────┐
                    ▼                                                   ▼
       [7 Predicted Aspects (r̂₁..r̂₇)]                       [Aspect Attention Pooling]
       Evaluated with Masked Loss (I != -1)                 Logit_k = ⟨q_u, i_k*⟩ / 4.0
                                                            α_k = Softmax(Logit_k)
                    │                                                   │
                    └─────────────────────────┬─────────────────────────┘
                                              ▼
                                 [Overall Rating Prediction]
                                 r̂₀ = Σ (α_k × r̂_k)
```

---

## 2. Every Mathematical Function in the Model

### A. Input Projections & Representations
1. **User ID:** $v_u = \text{Embedding}(u) \in \mathbb{R}^{64}$
2. **Hotel ID:** $v_i = \text{Embedding}(i) \in \mathbb{R}^{64}$
3. **Log-Price Projection:** $p_i = \frac{\log(\text{Price}_i + 1) - \mu_p}{\sigma_p} \in \mathbb{R}^1 \longrightarrow e_{\text{price}} = \text{ReLU}(W_p p_i + b_p) \in \mathbb{R}^{16}$
4. **Transformer Hotel Semantic Vector:** $e_{\text{text}} \in \mathbb{R}^{384}$ extracted from `sentence-transformers/all-MiniLM-L6-v2`
5. **Tower Projections:**
   $$u^* = \text{ReLU}(W_u v_u + b_u) \in \mathbb{R}^{128}$$
   $$i^* = \text{ReLU}(W_i [v_i \;\|\; e_{\text{price}} \;\|\; e_{\text{text}}] + b_i) \in \mathbb{R}^{128}$$

### B. 7 Multi-Head Aspect Projections
For each criterion $k \in \{1 \dots 7\}$ (Value, Rooms, Location, Cleanliness, Front Desk, Service, Business):
$$u_k^* = u^* \cdot W_{u, k} \in \mathbb{R}^{16}$$
$$i_k^* = i^* \cdot W_{i, k} \in \mathbb{R}^{16}$$
$$\hat{r}_k = \text{Sigmoid}\big(\langle u_k^*, i_k^* \rangle + b_k\big) \times 4.0 + 1.0 \quad \in [1.0, 5.0]$$

### C. Scaled Dot-Product Attention for Overall Rating
The user tower generates an aspect query $q_u = W_q u^* \in \mathbb{R}^{16}$:
$$\text{Logit}_k = \frac{\langle q_u, i_k^* \rangle}{\sqrt{16}} = \frac{\langle q_u, i_k^* \rangle}{4.0}$$
$$\alpha_k = \frac{\exp(\text{Logit}_k)}{\sum_{j=1}^7 \exp(\text{Logit}_j)}, \quad \sum_{k=1}^7 \alpha_k = 1.0$$
$$\hat{r}_0 = \sum_{k=1}^7 \alpha_k \hat{r}_k$$

---

## 3. Backpropagation, Loss Function, and Regularizer

### A. Multi-Task Composite Loss
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{overall}} + \lambda \mathcal{L}_{\text{aspect}}$$

* **Overall MAE Loss:**
  $$\mathcal{L}_{\text{overall}} = \frac{1}{B} \sum_{b=1}^B \big| \hat{r}_{0, b} - r_{0, b}^* \big|$$
* **Masked Aspect Loss (Zero Data Discard):**
  $$\mathcal{L}_{\text{aspect}} = \frac{1}{B} \sum_{b=1}^B \sum_{k=1}^7 \mathbb{I}(r_{k, b}^* \ne -1) \cdot \big| \hat{r}_{k, b} - r_{k, b}^* \big|$$

### B. Optimizer & Regularization
* **Optimizer:** AdamW ($\text{lr} = 1\times 10^{-3}$, cosine decay to $1\times 10^{-5}$)
* **Weight Decay:** $\lambda_{\text{reg}} = 1\times 10^{-4}$ (decoupled $\ell_2$ penalty)
* **Dropout:** $p = 0.15$ on tower dense layers
