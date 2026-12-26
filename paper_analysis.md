# Research Paper Analysis: Deep Multi-Criteria Collaborative Filtering

**Paper:** *A novel deep multi-criteria collaborative filtering model for recommendation system*  
**Authors:** Nour Nassar, Assef Jafar, Yasser Rahhal (Higher Institute for Applied Sciences and Technology, Damascus, Syria)  
**Journal:** *Knowledge-Based Systems*, Volume 187, 2020, Article 104811 (Elsevier)  
**DOI:** [10.1016/j.knosys.2019.06.019](https://doi.org/10.1016/j.knosys.2019.06.019)  
**Reference PDF:** Nassar et al. (Elsevier *Knowledge-Based Systems*, Vol. 187, 2020) — [DOI Link](https://doi.org/10.1016/j.knosys.2019.06.019)

---

## 1. Executive Summary & Core Objective

The paper introduces the first recommender system framework that combines **Multi-Criteria Recommender Systems (MCRS)**, **Collaborative Filtering (CF)**, and **Deep Neural Networks (DNN)**. 

### Core Hypothesis
Traditional CF models collapse user feedback into a single scalar rating (e.g., overall 1–5 stars), which obscures *why* a user liked or disliked an item. Multi-criteria ratings provide rich, aspect-level signals (e.g., Cleanliness, Location, Service). By using deep learning to model both:
1. User/item interactions across individual criteria, and
2. The non-linear aggregation mapping criteria ratings to the overall rating,  
the system achieves superior rating prediction accuracy and Top-$K$ ranking metrics compared to both classical matrix factorization algorithms and single-target deep neural networks.

---

## 2. Model Architecture & Workflow

The model follows Adomavicius & Kwon's (2007) **aggregation-function-based paradigm** decomposed into two decoupled deep neural networks:

```
[User ID]  ──> [User Embedding (d=64)]  ┐
                                         ├─> [Concat (128)] ──> [Criteria DNN (Dense ReLU)] ──> [Predicted Criteria Ratings (k=7)]
[Item ID]  ──> [Item Embedding (d=64)]  ┘                                                                     │
                                                                                                              ▼ [Standardization (z-score)]
                                                                                               [Overall DNN (Dense ReLU)]
                                                                                                              │
                                                                                                              ▼
                                                                                                   [Predicted Overall Rating r₀]
```

### Stage 1: Criteria Ratings DNN
- **Input:** Categorical User ID and Hotel ID mapped to continuous, dense latent embedding vectors $v_u \in \mathbb{R}^{64}$ and $v_i \in \mathbb{R}^{64}$ (random normal initialization $\mu=0, \sigma=0.05$).
- **Representation:** Concatenation $x = [v_u; v_i] \in \mathbb{R}^{128}$.
- **Hidden Layers:** 5 dense feedforward layers with ReLU activations:  
  $$128 \rightarrow 64 \rightarrow 32 \rightarrow 16 \rightarrow 8$$
- **Output Layer:** 7 linear/ReLU units predicting the 7 aspect criteria ratings:
  $$\hat{\mathbf{r}}_{ui} = [\hat{r}_1, \hat{r}_2, \dots, \hat{r}_7]^T$$
- **Optimization:** Mean Absolute Error (MAE) loss, Adam optimizer ($\text{lr} = 0.001$), batch size 512.

### Stage 2: Overall Rating DNN (Aggregation Function $f$)
- **Input:** Multi-criteria ratings vector $\mathbf{r} = [r_1, \dots, r_k]$. Continuous features are normalized via z-score scaling:
  $$z_k = \frac{r_k - \mu_k}{\sigma_k}$$
- **Hidden Layers:** 4 dense feedforward layers with ReLU activations:  
  $$64 \rightarrow 32 \rightarrow 16 \rightarrow 8$$
- **Output Layer:** 1 scalar neuron predicting the overall rating $\hat{r}_0$.
- **Optimization:** MAE loss, Adam optimizer ($\text{lr} = 0.001$), batch size 512.

### Inference & Recommendation Pipeline
1. **Predict Criteria:** Pass $(u, i)$ through Criteria Ratings DNN $\rightarrow [\hat{r}_1, \dots, \hat{r}_7]$.
2. **Normalize & Aggregate:** Standardize $[\hat{r}_1, \dots, \hat{r}_7]$ using training set means and standard deviations, then pass into Overall Rating DNN $\rightarrow \hat{r}_0$.
3. **Rank & Recommend:** Sort unrated items by predicted $\hat{r}_0$ to yield Top-$K$ recommendations.

---

## 3. Dataset & Alignment with Workspace

The paper conducts empirical validation directly on the **TripAdvisor** multi-criteria dataset, corresponding directly to the files present in this workspace:
- Workspace raw file: `00040-00000001.dat` ([PrefLib TripAdvisor Dataset 00040](https://preflib.github.io/PrefLib-Jekyll/dataset/00040))
- **Aspect Criteria (7 criteria + 1 overall, scale 1–5):**
  1. Value
  2. Rooms
  3. Location
  4. Cleanliness
  5. Check in / Front desk
  6. Service
  7. Business service
  8. Overall

### Paper Experimental Subset
While the full PrefLib collection contains 246,399 ratings, the authors extracted a complete filtered subset where all 7 criteria ratings were explicitly provided (discarding `-1` / missing entries):
- **Users:** 72,119
- **Hotels:** 1,850
- **Total complete ratings:** 81,085
- **Sparsity:** 99.94%

---

## 4. Empirical Evaluation & Benchmark Results

The paper utilized 5-fold cross-validation (80% train / 1% validation / 20% test) across 6 evaluation metrics:
- **Error Metric:** Mean Absolute Error (MAE, lower is better)
- **Top-$K$ Recommendation Metrics:** $F_1$, $F_2$, Fraction of Concordant Pairs (FCP), Mean Average Precision (MAP), Mean Reciprocal Rank (MRR) (higher is better)

### Performance Comparison (Table 6 in Paper)

| Model | MAE (↓) | $F_1$ (↑) | $F_2$ (↑) | FCP (↑) | MAP (↑) | MRR (↑) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SVD** | 0.8071 ± 0.0043 | 0.8370 ± 0.0035 | 0.7951 ± 0.0031 | 0.5024 ± 0.0210 | 0.3935 ± 0.0057 | 0.7272 ± 0.0054 |
| **SVD++** | 0.8222 ± 0.0071 | 0.8390 ± 0.0035 | 0.7991 ± 0.0057 | 0.5092 ± 0.0056 | 0.3483 ± 0.0049 | 0.7513 ± 0.0018 |
| **SlopeOne** | 0.9160 ± 0.0053 | 0.8666 ± 0.0018 | 0.9248 ± 0.0011 | 0.5096 ± 0.0661 | 0.3006 ± 0.0026 | 0.7502 ± 0.0037 |
| **Baseline Estimates** | 0.8094 ± 0.0019 | 0.8391 ± 0.0020 | 0.7986 ± 0.0029 | 0.5025 ± 0.0117 | 0.3881 ± 0.0023 | 0.7374 ± 0.0028 |
| **KNN with Baseline** | 0.8115 ± 0.0041 | 0.8388 ± 0.0019 | 0.7984 ± 0.0031 | 0.5097 ± 0.0127 | 0.3865 ± 0.0041 | 0.7360 ± 0.0010 |
| **Single End-to-End DNN** | 0.7855 ± 0.0153 | 0.8572 ± 0.0024 | 0.9176 ± 0.0057 | 0.4957 ± 0.0102 | 0.4481 ± 0.0091 | 0.7244 ± 0.0092 |
| **Proposed Model (Ours)** | **0.7552 ± 0.0050** | **0.8769 ± 0.0043** | **0.9295 ± 0.0014** | **0.5126 ± 0.0160** | **0.4643 ± 0.0072** | **0.7664 ± 0.0039** |

### Key Experimental Insights
1. **Multi-Criteria Superiority:** The two-stage multi-criteria model outperformed the direct **Single DNN** (0.7552 vs 0.7855 MAE), demonstrating that explicitly predicting aspect ratings acts as an effective inductive prior / regularizer for overall preference learning.
2. **Optimizer Benchmarking:** Adam achieved the lowest MAE (0.7552) vs Adagrad (0.7565), RMSprop (0.7612), Adamax (0.7919), Adadelta (0.9112), and SGD (3.2805).
3. **Criteria Difficulty (MAE per Aspect):**
   - Cleanliness: `0.6324` (most predictable aspect)
   - Location: `0.6581`
   - Service: `0.7401`
   - Check in / front desk: `0.7582`
   - Rooms: `0.7612`
   - Value: `0.8195`
   - Business service: `0.8774` (hardest aspect to predict)
   - *Mean Aspect Error:* `0.7495 ± 0.0073`

---

## 5. Technical Implications for Implementation on Current Dataset

1. **Decoupled vs Joint End-to-End Training:**
   - In the paper, the two networks are trained independently (Stage 1 trained on user-hotel criteria ratings; Stage 2 trained on ground-truth criteria-to-overall rating pairs).
   - This prevents gradient explosion/interference across disparate prediction targets and avoids requiring full end-to-end backprop during stage 1 tuning.
2. **Handling Missing Criteria in Raw Data:**
   - The paper filtered down to rows where all 7 aspects $\ge 1$.
   - In `00040-00000001.dat`, many rows contain `-1` (missing aspects). To reproduce the paper's exact setup, filter rows satisfying:
     $$\text{All aspect ratings} \in [1, 5]$$
3. **Extension Opportunities (Author-Noted):**
   - Incorporating review texts (using NLP / Transformers / BERT / LSTM) from files `00040-00000002.dat` through `00040-00000004.dat` to extract aspect sentiments directly.
   - Using Autoencoders (CDAE / Mult-VAE) or Graph Neural Networks (GCNs) for user-item representation learning.
