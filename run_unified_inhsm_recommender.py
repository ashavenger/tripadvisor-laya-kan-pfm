"""
run_unified_inhsm_recommender.py
================================
Unified Multi-Criteria Recommender System combining:
1. Multi-Criteria i-NHSM (Improved New Heuristic Similarity Model)
   - Collaborative Neighborhood Graph Convolutions (Top-10 neighbors)
   - Personalized Item-Item Collaborative Filtering with PSS Heuristic priors
2. Multi-Criteria KAN Splines (Kolmogorov-Arnold Networks)
   - Learnable RBF univariate splines aggregating 7 aspect utilities
3. Multimodal Transformer Cross-Attention
   - Dynamic traveler persona querying 8 semantic review patch tokens per hotel
4. Deep Contextual Persona Generator
   - 66 city embeddings + city-relative price ratios + Fourier seasonal harmonics
5. Pairwise Factorization Machine (PFM)
   - O(M * D) second-order feature interactions across 6 modalities
6. Discrete Hurdle Decision Engine (Option A)
   - Probability masses over {1★, 2★, 3★, 4★, 5★} resolved via Bayes-optimal median

Strict zero-leakage temporal evaluation:
- Trained strictly on historical interactions up to May 2008
- Evaluated on held-out test reviews (Sep 2008 to Jan 2009)
"""

import os
import sys
import json
import time
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

def seed_everything(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

seed_everything(42)

# ==============================================================================
# 1. BAYES-OPTIMAL CONTINUOUS MEDIAN PREDICTOR
# ==============================================================================
def compute_continuous_median(probs):
    cdf = torch.cumsum(probs, dim=-1)
    B = probs.shape[0]
    medians = torch.zeros(B, dtype=torch.float32, device=probs.device)
    probs_np = probs.detach().cpu().numpy()
    cdf_np = cdf.detach().cpu().numpy()
    
    for b in range(B):
        p = probs_np[b]
        c = cdf_np[b]
        idx = np.where(c >= 0.5)[0][0]
        if idx == 0:
            frac = 0.5 / max(p[0], 1e-6)
            med = 1.0 + frac * 0.5
        else:
            prev_cdf = c[idx - 1]
            frac = (0.5 - prev_cdf) / max(p[idx], 1e-6)
            med = (idx + 0.5) + frac
        medians[b] = float(np.clip(med, 1.0, 5.0))
    return medians


# ==============================================================================
# 2. KOLMOGOROV-ARNOLD NETWORK (KAN) LAYER
# ==============================================================================
class KANLinear(nn.Module):
    """
    Kolmogorov-Arnold Network Layer with learnable Gaussian RBF edge splines.
    """
    def __init__(self, in_features, out_features, num_grids=8):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_grids = num_grids

        self.base_weight = nn.Parameter(torch.randn(out_features, in_features) * 0.05)
        self.base_act = nn.SiLU()

        self.spline_weight = nn.Parameter(torch.randn(out_features, in_features, num_grids) * 0.05)
        grid = torch.linspace(-2.0, 2.0, num_grids)
        self.register_buffer('grid', grid)
        self.h = float((grid[-1] - grid[0]) / (num_grids - 1))

    def forward(self, x):
        base_out = F.linear(self.base_act(x), self.base_weight)
        diff = x.unsqueeze(-1) - self.grid
        basis = torch.exp(-((diff / self.h) ** 2))
        spline_out = torch.einsum('bik,oik->bo', basis, self.spline_weight)
        return base_out + spline_out


# ==============================================================================
# 3. PAIRWISE FACTORIZATION MACHINE (PFM)
# ==============================================================================
class PairwiseFactorizationMachine(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, field_vectors):
        sum_vec = torch.sum(field_vectors, dim=1)
        sum_sq = sum_vec ** 2
        sq_vec = field_vectors ** 2
        sq_sum = torch.sum(sq_vec, dim=1)
        return 0.5 * (sum_sq - sq_sum)


# ==============================================================================
# 4. DEEP CONTEXTUAL PERSONA GENERATOR
# ==============================================================================
class ContextualPersonaGenerator(nn.Module):
    def __init__(self, num_cities=66, persona_dim=64):
        super().__init__()
        self.city_emb = nn.Embedding(num_cities, 32)
        self.price_ratio_mlp = nn.Sequential(
            nn.Linear(2, 16),
            nn.GELU(),
            nn.Linear(16, 16)
        )
        self.temporal_mlp = nn.Sequential(
            nn.Linear(5, 16),
            nn.GELU(),
            nn.Linear(16, 16)
        )
        self.generator = nn.Sequential(
            nn.Linear(32 + 16 + 16, persona_dim),
            nn.LayerNorm(persona_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(persona_dim, persona_dim),
            nn.LayerNorm(persona_dim)
        )

    def forward(self, city_idx, price_features, temporal_features):
        c_e = self.city_emb(city_idx)
        p_e = self.price_ratio_mlp(price_features)
        t_e = self.temporal_mlp(temporal_features)
        ctx = torch.cat([c_e, p_e, t_e], dim=-1)
        return self.generator(ctx)


# ==============================================================================
# 5. UNIFIED i-NHSM RECOMMENDER ARCHITECTURE
# ==============================================================================
class UnifiedINHSMRecommender(nn.Module):
    def __init__(self, num_hotels, num_cities, hotel_tokens_tensor, 
                 inhsm_topk_indices, inhsm_topk_weights,
                 hidden_dim=64, subspace_dim=16):
        super().__init__()
        self.num_hotels = num_hotels
        self.hidden_dim = hidden_dim
        self.subspace_dim = subspace_dim

        # Precomputed zero-leakage tensors
        self.register_buffer('hotel_tokens', hotel_tokens_tensor)
        self.register_buffer('topk_indices', inhsm_topk_indices)
        self.register_buffer('topk_weights', inhsm_topk_weights)

        # 1. Dynamic Contextual Persona Generator
        self.persona_generator = ContextualPersonaGenerator(num_cities=num_cities, persona_dim=hidden_dim)

        # 2. Hotel Tabular Embeddings
        self.hotel_emb = nn.Embedding(num_hotels, 32)
        self.hotel_bias = nn.Embedding(num_hotels, 1)
        nn.init.zeros_(self.hotel_bias.weight)
        self.price_proj = nn.Sequential(nn.Linear(1, 16), nn.GELU())
        self.aspect_prior_proj = nn.Sequential(nn.Linear(7, 16), nn.GELU())
        self.hotel_mlp = nn.Sequential(
            nn.Linear(32 + 1 + 16 + 16, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # 3. i-NHSM Collaborative Neighborhood Aggregator (Graph Convolution)
        self.inhsm_cf_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # 4. Inductive User Past Taste Tower
        self.user_hist_mlp = nn.Sequential(
            nn.Linear(103, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.user_query = nn.Parameter(torch.randn(hidden_dim) * 0.05)

        # 5. Direct Item-Item CF Signal Projector
        # Features: [CF_pred_rating, max_sim, mean_sim]
        self.cf_signal_proj = nn.Sequential(
            nn.Linear(3, 16),
            nn.GELU(),
            nn.Linear(16, hidden_dim)
        )

        # 6. Transformer Multi-Token Cross-Attention
        self.text_proj = nn.Linear(384, hidden_dim)
        self.cross_attn = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=4, batch_first=True)
        self.attn_norm = nn.LayerNorm(hidden_dim)

        # 7. Multi-Criteria Aspect Subspaces (0.2871 Golden Bridge)
        self.W_u = nn.Parameter(torch.randn(7, hidden_dim, subspace_dim) * 0.05)
        self.W_i = nn.Parameter(torch.randn(7, hidden_dim, subspace_dim) * 0.05)
        self.aspect_classifier = nn.Sequential(
            nn.Linear(subspace_dim, 32),
            nn.GELU(),
            nn.Linear(32, 5)
        )

        # 8. KAN Spline Non-Linear Aspect Utility Layer
        self.kan_aspect = KANLinear(in_features=7, out_features=subspace_dim, num_grids=8)

        # 9. Pairwise Factorization Machine (PFM) across 6 Fields:
        # F1: User Persona
        # F2: Hotel Tabular
        # F3: i-NHSM Collaborative Embedding
        # F4: Cross-Attended Text
        # F5: KAN Multi-Criteria Utility
        # F6: CF Direct Signal
        self.u_field = nn.Linear(hidden_dim, subspace_dim)
        self.h_field = nn.Linear(hidden_dim, subspace_dim)
        self.cf_field = nn.Linear(hidden_dim, subspace_dim)
        self.t_field = nn.Linear(hidden_dim, subspace_dim)
        self.k_field = nn.Linear(subspace_dim, subspace_dim)
        self.s_field = nn.Linear(hidden_dim, subspace_dim)
        self.pfm = PairwiseFactorizationMachine()

        # Fused Feature Projection
        # Dim: PFM(16) + AspectEV(7) + HotelBias(1) + AttendedText(64) + CF_Signal(64) + INHSM_CF(64) = 216
        fused_in_dim = subspace_dim + 7 + 1 + hidden_dim + hidden_dim + hidden_dim
        self.feature_proj = nn.Sequential(
            nn.Linear(fused_in_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 64),
            nn.LayerNorm(64)
        )

        # 10. Discrete Hurdle Decision Engine (Option A)
        self.hurdle_gate = nn.Sequential(
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, 1)
        )

        self.disaster_expert = nn.Sequential(
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, 2)
        )

        self.quality_expert = nn.Sequential(
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, 3)
        )

        self.register_buffer('star_values', torch.arange(1.0, 6.0, dtype=torch.float32))

    def forward(self, h_idx, price, h_aspects, hist_f, hist_mask, 
                city_idx, price_feats, temp_feats, cf_signals, training=True):
        B = h_idx.shape[0]

        # 1. Synthesize Dynamic Contextual Persona
        persona_vec = self.persona_generator(city_idx, price_feats, temp_feats) # [B, 64]

        # 2. Hotel Tabular Representation
        h_e = self.hotel_emb(h_idx)
        h_b = self.hotel_bias(h_idx)
        p_e = self.price_proj(price)
        a_e = self.aspect_prior_proj(h_aspects)
        h_rep = self.hotel_mlp(torch.cat([h_e, h_b, p_e, a_e], dim=-1)) # [B, 64]

        # 3. i-NHSM Collaborative Neighborhood Aggregation
        # Extract top-K neighbor indices and weights for the target hotels
        # h_idx: [B]
        # topk_indices: [num_hotels, K]
        # topk_weights: [num_hotels, K]
        neigh_idx = self.topk_indices[h_idx] # [B, K]
        neigh_w = self.topk_weights[h_idx]   # [B, K]
        # Gather neighbor embeddings
        neigh_e = self.hotel_emb(neigh_idx)  # [B, K, 32]
        # Weighted sum: [B, 32]
        cf_neigh_emb = torch.sum(neigh_e * neigh_w.unsqueeze(-1), dim=1)
        # Pad with dummy zeros to match hotel_mlp input or project directly
        cf_raw = torch.cat([cf_neigh_emb, h_b, p_e, a_e], dim=-1)
        cf_rep = self.inhsm_cf_proj(self.hotel_mlp(cf_raw)) # [B, 64]

        # 4. User Past History Tower
        hist_reps = self.user_hist_mlp(hist_f)
        scores = torch.einsum('bmd,d->bm', hist_reps, self.user_query) / (self.hidden_dim ** 0.5)
        scores = scores.masked_fill(hist_mask == 0.0, -1e9)
        attn_w = torch.softmax(scores, dim=-1)
        has_hist = (hist_mask.sum(dim=-1, keepdim=True) > 0).float()
        agg_hist = torch.einsum('bm,bmd->bd', attn_w, hist_reps) * has_hist
        if training:
            keep = (torch.rand(B, 1, device=agg_hist.device) > 0.5).float()
            agg_hist = agg_hist * keep

        u_rep = persona_vec + agg_hist # [B, 64]

        # 5. Direct Item-Item CF Signal Projector
        cf_sig_rep = self.cf_signal_proj(cf_signals) # [B, 64]

        # 6. Transformer Cross-Attention over Hotel Text
        h_tokens = self.hotel_tokens[h_idx]
        kv = self.text_proj(h_tokens)
        q = u_rep.unsqueeze(1)
        attn_out, _ = self.cross_attn(query=q, key=kv, value=kv)
        t_rep = self.attn_norm(q + attn_out).squeeze(1) # [B, 64]

        # 7. Multi-Criteria Aspect Prediction (Auxiliary Heads)
        u_k = torch.einsum('bd,kdc->bkc', u_rep, self.W_u)
        i_k = torch.einsum('bd,kdc->bkc', h_rep, self.W_i)
        aspect_feats = u_k * i_k
        aspect_logits = self.aspect_classifier(aspect_feats) # [B, 7, 5]
        aspect_probs = torch.softmax(aspect_logits, dim=-1)
        aspect_ev = torch.sum(aspect_probs * self.star_values.view(1, 1, 5), dim=-1) # [B, 7]

        # 8. KAN Spline Aspect Utility Transformation
        kan_util = self.kan_aspect(aspect_ev) # [B, 16]

        # 9. PFM 2nd-Order Factorization across 6 Modalities
        f1 = self.u_field(u_rep).unsqueeze(1)
        f2 = self.h_field(h_rep).unsqueeze(1)
        f3 = self.cf_field(cf_rep).unsqueeze(1)
        f4 = self.t_field(t_rep).unsqueeze(1)
        f5 = self.k_field(kan_util).unsqueeze(1)
        f6 = self.s_field(cf_sig_rep).unsqueeze(1)

        fields = torch.cat([f1, f2, f3, f4, f5, f6], dim=1) # [B, 6, 16]
        pfm_inter = self.pfm(fields) # [B, 16]

        # 10. Fused Engine Input
        fused = torch.cat([pfm_inter, aspect_ev, h_b, t_rep, cf_sig_rep, cf_rep], dim=-1)
        rep = self.feature_proj(fused) # [B, 64]

        # 11. Discrete Hurdle Decision Engine
        hurdle_logit = self.hurdle_gate(rep) # [B, 1]
        p_disaster = torch.sigmoid(hurdle_logit)

        disaster_logits = self.disaster_expert(rep)
        p_disaster_dist = torch.softmax(disaster_logits, dim=-1) # [B, 2] -> {1★, 2★}

        quality_logits = self.quality_expert(rep)
        p_quality_dist = torch.softmax(quality_logits, dim=-1)   # [B, 3] -> {3★, 4★, 5★}

        probs_12 = p_disaster * p_disaster_dist
        probs_345 = (1.0 - p_disaster) * p_quality_dist
        probs_5 = torch.cat([probs_12, probs_345], dim=-1) # [B, 5]

        pred_ev = torch.sum(probs_5 * self.star_values, dim=-1)
        pred_med = compute_continuous_median(probs_5)

        return {
            'aspect_logits': aspect_logits,
            'aspect_ev': aspect_ev,
            'hurdle_logit': hurdle_logit,
            'p_disaster': p_disaster,
            'probs_5': probs_5,
            'pred_ev': pred_ev,
            'pred_med': pred_med
        }


# ==============================================================================
# 6. DATASET WITH i-NHSM CF SIGNALS & CONTEXTUAL PIPELINE
# ==============================================================================
class UnifiedINHSMDataset(Dataset):
    def __init__(self, df, hotel_to_idx, city_to_idx, city_median_prices, 
                 price_mean, price_std, hotel_aspect_means, 
                 user_history_dict, inhsm_matrix, hotel_mu, max_hist=5):
        
        self.hotel_indices = torch.tensor([hotel_to_idx.get(str(h), 0) for h in df['hotel_id']], dtype=torch.long)
        raw_prices = np.maximum(df['price'].values, 0)
        log_prices = np.log(raw_prices + 1.0)
        norm_prices = (log_prices - price_mean) / (price_std + 1e-8)
        self.prices = torch.tensor(norm_prices, dtype=torch.float32).unsqueeze(-1)

        raw_overall = df['overall_rating'].values
        self.overall_continuous = torch.tensor(raw_overall, dtype=torch.float32)
        self.overall_mask = torch.tensor((raw_overall >= 1.0).astype(np.float32), dtype=torch.float32)
        self.overall_class = torch.tensor(np.maximum(raw_overall - 1.0, 0.0).astype(np.int64), dtype=torch.long)
        self.is_disaster = torch.tensor((raw_overall <= 2.0).astype(np.float32), dtype=torch.float32)

        aspect_cols = ['value_rating', 'rooms_rating', 'location_rating', 
                       'cleanliness_rating', 'front_desk_rating', 'service_rating', 'business_rating']
        raw_aspects = df[aspect_cols].values
        self.aspect_continuous = torch.tensor(raw_aspects, dtype=torch.float32)
        self.aspect_mask = torch.tensor((raw_aspects != -1.0).astype(np.float32), dtype=torch.float32)
        self.aspect_class = torch.tensor(np.maximum(raw_aspects - 1.0, 0.0).astype(np.int64), dtype=torch.long)

        self.user_ids = df['user_id'].values
        self.hotel_ids = df['hotel_id'].values
        self.hotel_aspect_priors = torch.tensor([hotel_aspect_means[hotel_to_idx.get(str(h), 0)] for h in df['hotel_id']], dtype=torch.float32)

        # Contextual Features
        self.city_indices = torch.tensor([city_to_idx.get(loc, 0) for loc in df['location']], dtype=torch.long)

        # Relative Price Ratio
        price_feats = []
        for loc, p in zip(df['location'], raw_prices):
            med_p = city_median_prices.get(loc, 150.0)
            ratio = p / max(med_p, 10.0)
            price_feats.append([np.log(ratio + 1e-4), np.log(p + 1.0)])
        self.price_features = torch.tensor(price_feats, dtype=torch.float32)

        # Temporal Harmonic / Seasonality Features
        dates = pd.to_datetime(df['date'], format='%m/%d/%Y', errors='coerce')
        months = dates.dt.month.fillna(6).values
        days = dates.dt.dayofyear.fillna(180).values
        years = dates.dt.year.fillna(2005).values

        sin_m = np.sin(2.0 * np.pi * months / 12.0)
        cos_m = np.cos(2.0 * np.pi * months / 12.0)
        sin_d = np.sin(2.0 * np.pi * days / 365.0)
        cos_d = np.cos(2.0 * np.pi * days / 365.0)
        drift = (years - 2001.0) / 8.0
        temp_feats = np.stack([sin_m, cos_m, sin_d, cos_d, drift], axis=1)
        self.temporal_features = torch.tensor(temp_feats, dtype=torch.float32)

        self.max_hist = max_hist
        self.user_history_dict = user_history_dict
        self.hotel_aspect_means = hotel_aspect_means
        self.hotel_to_idx = hotel_to_idx
        self.inhsm_matrix = inhsm_matrix
        self.hotel_mu = hotel_mu

        # Precompute CF signals for each sample
        print(f"Precomputing i-NHSM collaborative signals for {len(df):,} samples...")
        cf_signals = []
        for uid, hid in zip(self.user_ids, self.hotel_ids):
            h_idx = self.hotel_to_idx.get(str(hid), 0)
            past_reviews = self.user_history_dict.get(uid, [])
            valid_past = [r for r in past_reviews if str(r['hotel_id']) != str(hid)]
            
            if len(valid_past) == 0:
                # Stranger cold-start: fallback to hotel historical mean, zero similarity
                cf_signals.append([float(self.hotel_mu[h_idx]), 0.0, 0.0])
            else:
                # Item-Item CF prediction using i-NHSM weights
                sims = []
                devs = []
                for r in valid_past:
                    j_idx = self.hotel_to_idx.get(str(r['hotel_id']), 0)
                    s_ij = float(self.inhsm_matrix[h_idx, j_idx])
                    sims.append(s_ij)
                    devs.append(r['overall'] - self.hotel_mu[j_idx])
                
                sims = np.array(sims, dtype=np.float32)
                devs = np.array(devs, dtype=np.float32)
                sum_s = np.sum(np.abs(sims))
                if sum_s > 1e-4:
                    cf_pred = self.hotel_mu[h_idx] + np.sum(sims * devs) / sum_s
                else:
                    cf_pred = self.hotel_mu[h_idx]
                cf_pred = float(np.clip(cf_pred, 1.0, 5.0))
                max_s = float(np.max(sims))
                mean_s = float(np.mean(sims))
                cf_signals.append([cf_pred, max_s, mean_s])

        self.cf_signals = torch.tensor(cf_signals, dtype=torch.float32)
        print("Precomputation of CF signals complete.")

    def __len__(self):
        return len(self.hotel_indices)

    def __getitem__(self, idx):
        uid = self.user_ids[idx]
        hid = self.hotel_ids[idx]
        past_reviews = self.user_history_dict.get(uid, [])
        valid_past = [r for r in past_reviews if str(r['hotel_id']) != str(hid)][:self.max_hist]

        hist_feats = torch.zeros(self.max_hist, 103, dtype=torch.float32)
        hist_mask = torch.zeros(self.max_hist, dtype=torch.float32)

        for i, rev in enumerate(valid_past):
            h_idx = self.hotel_to_idx.get(str(rev['hotel_id']), 0)
            h_mean = self.hotel_aspect_means[h_idx]
            rev_asp = rev['aspects']
            res = np.where(rev_asp != -1.0, rev_asp - h_mean, 0.0)
            hist_feats[i, 96:] = torch.tensor(res, dtype=torch.float32)
            hist_mask[i] = 1.0

        return (
            self.hotel_indices[idx], self.prices[idx], self.hotel_aspect_priors[idx],
            hist_feats, hist_mask,
            self.city_indices[idx], self.price_features[idx], self.temporal_features[idx],
            self.cf_signals[idx],
            self.overall_continuous[idx], self.overall_class[idx], self.overall_mask[idx], self.is_disaster[idx],
            self.aspect_class[idx], self.aspect_mask[idx]
        )


# ==============================================================================
# 7. TRAINING & BENCHMARK SUITE
# ==============================================================================
def run_unified_benchmark(train_samples=10000, epochs=8, batch_size=256, lr=1e-3):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("\n" + "=" * 90)
    print(f"  UNIFIED i-NHSM + KAN + TRANSFORMER RECOMMENDER BENCHMARK")
    print(f"  (Samples={train_samples:,}, Epochs={epochs}, BatchSize={batch_size}, LR={lr}, Device={device})")
    print("=" * 90)

    # 1. Load Data
    t0 = time.time()
    train_df = pd.read_parquet('data/train_temporal.parquet')
    test_df = pd.read_parquet('data/test_temporal.parquet')

    with open('data/hotel_to_idx.json', 'r') as f:
        hotel_to_idx = json.load(f)
    num_hotels = len(hotel_to_idx) + 1

    hotel_tokens = torch.load('data/hotel_tokens_temporal.pt', map_location='cpu', weights_only=True)
    inhsm_matrix = torch.load('data/inhsm_similarity_matrix.pt', map_location='cpu', weights_only=True).numpy()
    inhsm_graph = torch.load('data/inhsm_neighborhood_graph.pt', map_location='cpu', weights_only=True)
    
    topk_indices = inhsm_graph['topk_indices'] # [1850, 10]
    topk_weights = inhsm_graph['topk_weights'] # [1850, 10]
    hotel_mu = inhsm_graph['hotel_mu'].numpy()

    # Prepend row for index 0 (padding)
    topk_indices_padded = torch.zeros((num_hotels, 10), dtype=torch.long)
    topk_weights_padded = torch.zeros((num_hotels, 10), dtype=torch.float32)
    topk_indices_padded[1:] = topk_indices
    topk_weights_padded[1:] = topk_weights
    
    hotel_mu_padded = np.zeros(num_hotels, dtype=np.float32)
    hotel_mu_padded[1:] = hotel_mu

    # City mapping and median prices
    cities = train_df['location'].dropna().unique().tolist()
    city_to_idx = {c: i for i, c in enumerate(cities)}
    num_cities = len(city_to_idx)
    city_median_prices = train_df.groupby('location')['price'].median().to_dict()

    # Price stats
    valid_p = np.maximum(train_df['price'].values, 0)
    price_mean = float(np.mean(np.log(valid_p + 1.0)))
    price_std = float(np.std(np.log(valid_p + 1.0)))

    # Aspect Means per Hotel
    aspect_cols = ['value_rating', 'rooms_rating', 'location_rating', 
                   'cleanliness_rating', 'front_desk_rating', 'service_rating', 'business_rating']
    hotel_aspect_means = np.full((num_hotels, 7), 3.5, dtype=np.float32)
    h_groups = train_df.groupby('hotel_id')
    for hid, grp in h_groups:
        idx = hotel_to_idx.get(str(hid), 0)
        if idx > 0:
            asp_v = grp[aspect_cols].replace(-1.0, np.nan).mean().values
            asp_v = np.nan_to_num(asp_v, nan=3.5)
            hotel_aspect_means[idx] = asp_v

    # User History Dictionary (zero-leakage from train only!)
    anon_handles = {'ATripAdvisorMember', 'lass', '', 'None', 'nan'}
    user_history_dict = {}
    for uid, grp in train_df.groupby('user_id'):
        if uid in anon_handles or len(grp) <= 1:
            continue
        hist_list = []
        for _, row in grp.iterrows():
            hist_list.append({
                'hotel_id': str(row['hotel_id']),
                'overall': float(row['overall_rating']),
                'aspects': row[aspect_cols].values.astype(np.float32)
            })
        user_history_dict[uid] = hist_list

    print(f"Preprocessed metadata: {num_hotels} hotels, {num_cities} cities, {len(user_history_dict):,} real multi-review users in history.")

    # 2. Build Datasets
    # Sample balanced train subset for rapid rigorous benchmark
    star_dfs = []
    samples_per_star = train_samples // 5
    for star in [1.0, 2.0, 3.0, 4.0, 5.0]:
        sdf = train_df[train_df['overall_rating'] == star]
        n_take = min(samples_per_star, len(sdf))
        star_dfs.append(sdf.sample(n=n_take, random_state=42))
    train_subset = pd.concat(star_dfs).sample(frac=1.0, random_state=42).reset_index(drop=True)

    print(f"Creating Training Dataset ({len(train_subset):,} samples)...")
    train_ds = UnifiedINHSMDataset(
        train_subset, hotel_to_idx, city_to_idx, city_median_prices,
        price_mean, price_std, hotel_aspect_means, user_history_dict,
        inhsm_matrix, hotel_mu_padded
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)

    # Balanced Test Set (200 per star = 1000)
    test_star_dfs = []
    for star in [1.0, 2.0, 3.0, 4.0, 5.0]:
        sdf = test_df[test_df['overall_rating'] == star]
        test_star_dfs.append(sdf.sample(n=min(200, len(sdf)), random_state=42))
    balanced_test_df = pd.concat(test_star_dfs).sample(frac=1.0, random_state=42).reset_index(drop=True)

    print(f"Creating Balanced Test Dataset ({len(balanced_test_df):,} samples)...")
    balanced_test_ds = UnifiedINHSMDataset(
        balanced_test_df, hotel_to_idx, city_to_idx, city_median_prices,
        price_mean, price_std, hotel_aspect_means, user_history_dict,
        inhsm_matrix, hotel_mu_padded
    )
    balanced_test_loader = DataLoader(balanced_test_ds, batch_size=batch_size, shuffle=False)

    # 3. Initialize Model
    model = UnifiedINHSMRecommender(
        num_hotels=num_hotels,
        num_cities=num_cities,
        hotel_tokens_tensor=hotel_tokens,
        inhsm_topk_indices=topk_indices_padded,
        inhsm_topk_weights=topk_weights_padded,
        hidden_dim=64,
        subspace_dim=16
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Unified Model initialized. Trainable parameters: {total_params:,}")

    # Loss Functions & Optimizer
    ce_loss = nn.CrossEntropyLoss()
    bce_loss = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    # 4. Training Loop
    print("\nStarting Training...")
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        n_batches = 0
        ep_t0 = time.time()

        for batch in train_loader:
            (h_idx, price, h_asp, hist_f, hist_m, c_idx, p_feat, t_feat, cf_sig,
             y_cont, y_cls, y_mask, y_disaster, asp_cls, asp_mask) = [b.to(device) for b in batch]

            optimizer.zero_grad()
            out = model(h_idx, price, h_asp, hist_f, hist_m, c_idx, p_feat, t_feat, cf_sig, training=True)

            # Hurdle gate BCE loss
            l_hurdle = bce_loss(out['hurdle_logit'].squeeze(-1), y_disaster)

            # 5-star CE loss
            l_ce = F.nll_loss(torch.log(torch.clamp(out['probs_5'], min=1e-7)), y_cls)

            # Continuous L1 error loss
            l_mae = F.l1_loss(out['pred_ev'], y_cont)

            # Multi-criteria auxiliary aspect loss
            asp_logits_flat = out['aspect_logits'].view(-1, 5)
            asp_cls_flat = asp_cls.view(-1)
            asp_mask_flat = asp_mask.view(-1)
            if asp_mask_flat.sum() > 0:
                l_aspect = (F.cross_entropy(asp_logits_flat, asp_cls_flat, reduction='none') * asp_mask_flat).sum() / asp_mask_flat.sum()
            else:
                l_aspect = torch.tensor(0.0, device=device)

            loss = l_hurdle + 1.5 * l_ce + 0.5 * l_mae + 0.3 * l_aspect
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        scheduler.step()
        ep_elapsed = time.time() - ep_t0
        avg_loss = total_loss / max(n_batches, 1)

        # Quick validation check on balanced test
        model.eval()
        test_preds_ev = []
        test_preds_med = []
        test_trues = []

        with torch.no_grad():
            for batch in balanced_test_loader:
                (h_idx, price, h_asp, hist_f, hist_m, c_idx, p_feat, t_feat, cf_sig,
                 y_cont, y_cls, y_mask, y_disaster, asp_cls, asp_mask) = [b.to(device) for b in batch]
                out = model(h_idx, price, h_asp, hist_f, hist_m, c_idx, p_feat, t_feat, cf_sig, training=False)
                test_preds_ev.extend(out['pred_ev'].cpu().numpy())
                test_preds_med.extend(out['pred_med'].cpu().numpy())
                test_trues.extend(y_cont.cpu().numpy())

        test_preds_ev = np.array(test_preds_ev)
        test_preds_med = np.array(test_preds_med)
        test_trues = np.array(test_trues)

        mae_ev = np.mean(np.abs(test_preds_ev - test_trues))
        mae_med = np.mean(np.abs(test_preds_med - test_trues))
        print(f"Epoch {epoch:02d}/{epochs:02d} [{ep_elapsed:.1f}s] - Loss: {avg_loss:.4f} | Balanced MAE (EV): {mae_ev:.4f} | Balanced MAE (Median): {mae_med:.4f}")

    # ==============================================================================
    # 8. DETAILED EVALUATION ON BALANCED & NATURAL TEST SETS
    # ==============================================================================
    print("\n" + "=" * 90)
    print("  FINAL EVALUATION BREAKDOWN: UNIFIED i-NHSM RECOMMENDER")
    print("=" * 90)

    model.eval()
    balanced_test_df['pred_ev'] = test_preds_ev
    balanced_test_df['pred_med'] = test_preds_med

    print("\n--- BALANCED TEST PERFORMANCE BY STAR (200 SAMPLES EACH) ---")
    print(f"{'Star':<8}{'Count':<8}{'MAE (EV)':<12}{'MAE (Median)':<15}{'MedAE (Median)':<16}{'Within ±1★':<12}")
    print("-" * 75)
    for star in [1.0, 2.0, 3.0, 4.0, 5.0]:
        sub = balanced_test_df[balanced_test_df['overall_rating'] == star]
        mae_ev_s = np.mean(np.abs(sub['pred_ev'] - sub['overall_rating']))
        mae_med_s = np.mean(np.abs(sub['pred_med'] - sub['overall_rating']))
        medae_s = np.median(np.abs(sub['pred_med'] - sub['overall_rating']))
        acc_1_s = np.mean(np.abs(sub['pred_med'] - sub['overall_rating']) <= 1.0) * 100
        print(f"{int(star)}★{'':<6}{len(sub):<8}{mae_ev_s:<12.4f}{mae_med_s:<15.4f}{medae_s:<16.4f}{acc_1_s:<12.1f}%")

    total_mae_ev = np.mean(np.abs(balanced_test_df['pred_ev'] - balanced_test_df['overall_rating']))
    total_mae_med = np.mean(np.abs(balanced_test_df['pred_med'] - balanced_test_df['overall_rating']))
    total_medae = np.median(np.abs(balanced_test_df['pred_med'] - balanced_test_df['overall_rating']))
    print("-" * 75)
    print(f"BALANCED OVERALL MAE (EV):     {total_mae_ev:.4f}")
    print(f"BALANCED OVERALL MAE (Median): {total_mae_med:.4f}")
    print(f"BALANCED OVERALL MedAE:        {total_medae:.4f}")

    # Natural Test Set Evaluation (Sample 2,500 real test reviews)
    natural_sample = test_df.sample(n=2500, random_state=42).reset_index(drop=True)
    natural_ds = UnifiedINHSMDataset(
        natural_sample, hotel_to_idx, city_to_idx, city_median_prices,
        price_mean, price_std, hotel_aspect_means, user_history_dict,
        inhsm_matrix, hotel_mu_padded
    )
    natural_loader = DataLoader(natural_ds, batch_size=batch_size, shuffle=False)

    nat_preds_ev = []
    nat_preds_med = []
    nat_trues = []

    with torch.no_grad():
        for batch in natural_loader:
            (h_idx, price, h_asp, hist_f, hist_m, c_idx, p_feat, t_feat, cf_sig,
             y_cont, y_cls, y_mask, y_disaster, asp_cls, asp_mask) = [b.to(device) for b in batch]
            out = model(h_idx, price, h_asp, hist_f, hist_m, c_idx, p_feat, t_feat, cf_sig, training=False)
            nat_preds_ev.extend(out['pred_ev'].cpu().numpy())
            nat_preds_med.extend(out['pred_med'].cpu().numpy())
            nat_trues.extend(y_cont.cpu().numpy())

    natural_sample['pred_ev'] = nat_preds_ev
    natural_sample['pred_med'] = nat_preds_med

    nat_mae_ev = np.mean(np.abs(natural_sample['pred_ev'] - natural_sample['overall_rating']))
    nat_mae_med = np.mean(np.abs(natural_sample['pred_med'] - natural_sample['overall_rating']))
    nat_medae = np.median(np.abs(natural_sample['pred_med'] - natural_sample['overall_rating']))
    nat_rmse = np.sqrt(np.mean((natural_sample['pred_med'] - natural_sample['overall_rating']) ** 2))
    nat_within_1 = np.mean(np.abs(natural_sample['pred_med'] - natural_sample['overall_rating']) <= 1.0) * 100

    print("\n--- NATURAL REAL-WORLD TEST PERFORMANCE (N=2,500) ---")
    print(f"Natural Test MAE (EV):         {nat_mae_ev:.4f}")
    print(f"Natural Test MAE (Median):     {nat_mae_med:.4f}")
    print(f"Natural Test MedAE:            {nat_medae:.4f}")
    print(f"Natural Test RMSE:             {nat_rmse:.4f}")
    print(f"Natural Test Within ±1★:       {nat_within_1:.2f}%")

    # Audit Table (10 samples)
    print("\n" + "=" * 90)
    print("  INSPECTABLE 10-SAMPLE AUDIT TABLE (UNIFIED i-NHSM RECOMMENDER)")
    print("=" * 90)
    print(f"{'Idx':<4}{'Hotel ID':<10}{'City':<16}{'CF Signal':<12}{'True':<8}{'Pred EV':<10}{'Pred Med':<10}{'Abs Err':<10}")
    print("-" * 90)
    for i in range(10):
        row = natural_sample.iloc[i]
        hid = row['hotel_id']
        city = str(row['location'])[:14]
        cf_val = natural_ds.cf_signals[i][0].item()
        t_val = row['overall_rating']
        p_ev = row['pred_ev']
        p_med = row['pred_med']
        err = abs(p_med - t_val)
        print(f"{i+1:<4}{str(hid):<10}{city:<16}{cf_val:<12.2f}{t_val:<8.1f}{p_ev:<10.2f}{p_med:<10.2f}{err:<10.2f}")

    print("=" * 90)
    print(f"Benchmark completed in {time.time() - t0:.2f}s.")

if __name__ == "__main__":
    run_unified_benchmark()
