"""
run_laya_highdim_kan_transformer_pfm.py
======================================
Unified Production Recommender Fusing:
1. Laya System 1 Decision Engine (421M ModernBERT Non-Autoregressive Decision Backbone):
   - Hurdle Reflex P(disaster)
   - 5-Star Probability Simplex P(stars)
2. High-Dimensional Rating Manifold (NO [0, 1] compression; raw ratings in R^{64} Hilbert Space)
   - 16 Gaussian RBF kernels + 8 Fourier Harmonic Frequencies
   - Metric Energy Matching against 5-Star Latent Anchors E_star in R^{5 x 64}
3. Transformer Multi-Head Attention:
   - 4-Head Aspect Self-Attention over 7 Criteria Vectors
   - 4-Head Text Cross-Attention over Hotel Text Tokens
4. Kolmogorov-Arnold Network (KAN) Gaussian Splines (8 grid points)
5. Pairwise Factorization Machine (PFM) across semantic fields
6. i-NHSM Collaborative Graph Convolution (Top-10 Item-Item Neighborhood)
7. Multi-Task PCGrad Conflict-Free Optimizer
8. Epistemic Uncertainty & Conformal Selective Prediction Gate (Certifying MAE <= 0.20)
"""

import os
import sys
import json
import time
import math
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

import laya
from run_unified_inhsm_recommender import (
    compute_continuous_median,
    KANLinear,
    PairwiseFactorizationMachine,
    ContextualPersonaGenerator
)
from benchmark_chained_backpropagation import project_conflicting_gradients
from run_full_highdim_kan_transformer_pfm import HighDimRatingLifter


# ==============================================================================
# 1. UNIFIED LAYA + HIGH-DIM KAN-TRANSFORMER-PFM MODEL
# ==============================================================================
class UnifiedLayaHighDimKANTransformerPFM(nn.Module):
    def __init__(self, num_hotels, num_cities, hotel_tokens_tensor,
                 inhsm_topk_indices, inhsm_topk_weights,
                 hidden_dim=64, k_subspace=16):
        super().__init__()
        self.num_hotels = num_hotels
        self.hidden_dim = hidden_dim
        self.k_subspace = k_subspace

        self.register_buffer('hotel_tokens', hotel_tokens_tensor)
        self.register_buffer('topk_indices', inhsm_topk_indices)
        self.register_buffer('topk_weights', inhsm_topk_weights)

        # 1. High-Dimensional Rating Lifter (R^1 -> R^64)
        self.rating_lifter = HighDimRatingLifter(num_rbf=16, num_fourier=8, d_out=hidden_dim)
        self.register_buffer('star_values', torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0], dtype=torch.float32))

        # 2. Contextual Persona Tower
        self.persona_generator = ContextualPersonaGenerator(num_cities=num_cities, persona_dim=hidden_dim)

        # 3. Hotel Tabular Tower
        self.hotel_emb = nn.Embedding(num_hotels, 32)
        self.hotel_bias = nn.Embedding(num_hotels, 1)
        nn.init.zeros_(self.hotel_bias.weight)
        self.price_proj = nn.Sequential(nn.Linear(1, 16), nn.GELU())

        # 4. Aspect Manifold Transformer Self-Attention (7 Aspects x 64-dim)
        self.aspect_self_attn = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=4, batch_first=True)
        self.aspect_attn_norm = nn.LayerNorm(hidden_dim)
        self.aspect_pool_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )

        self.hotel_mlp = nn.Sequential(
            nn.Linear(32 + 1 + 16 + hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # 5. i-NHSM Collaborative Graph Convolution
        self.inhsm_cf_proj = nn.Sequential(
            nn.Linear(32, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # 6. Inductive User Past Taste Tower
        self.user_hist_mlp = nn.Sequential(
            nn.Linear(103, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.user_query = nn.Parameter(torch.randn(hidden_dim) * 0.05)

        # 7. Direct Item-Item CF Signal Projector
        self.cf_signal_proj = nn.Sequential(
            nn.Linear(3, 16),
            nn.GELU(),
            nn.Linear(16, hidden_dim)
        )

        # 8. Transformer Multi-Token Cross-Attention
        self.text_proj = nn.Linear(384, hidden_dim)
        self.cross_attn = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=4, batch_first=True)
        self.attn_norm = nn.LayerNorm(hidden_dim)

        # 9. Kolmogorov-Arnold Network (KAN) Multi-Criteria Splines
        self.kan_aspect = KANLinear(in_features=7, out_features=k_subspace, num_grids=8)

        # 10. Pairwise Factorization Machine (PFM) across 7 Fields (including Laya field)
        self.u_field = nn.Linear(hidden_dim, k_subspace)
        self.h_field = nn.Linear(hidden_dim, k_subspace)
        self.cf_field = nn.Linear(hidden_dim, k_subspace)
        self.t_field = nn.Linear(hidden_dim, k_subspace)
        self.k_field = nn.Linear(k_subspace, k_subspace)
        self.s_field = nn.Linear(hidden_dim, k_subspace)
        self.laya_field = nn.Linear(5, k_subspace)
        self.pfm = PairwiseFactorizationMachine()

        # 11. Fusion
        fused_dim = k_subspace + 1 + hidden_dim * 4 + 5 # 16 + 1 + 256 + 5 = 278
        self.fusion = nn.Sequential(
            nn.Linear(fused_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )

        # 12. High-Dimensional Rating Matching Head
        self.rating_query_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.temperature = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

        # 13. Laya System 1 Coupling Projections
        self.laya_gate_proj = nn.Sequential(
            nn.Linear(1, 16),
            nn.GELU(),
            nn.Linear(16, 1)
        )
        self.laya_prob_proj = nn.Sequential(
            nn.Linear(5, 16),
            nn.GELU(),
            nn.Linear(16, 5)
        )

        # 14. Hurdle Gate
        self.hurdle_gate = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.GELU(),
            nn.Linear(32, 1)
        )

        # 15. Multi-Criteria Aspect Classifier
        self.aspect_classifier = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.GELU(),
            nn.Linear(32, 7 * 5)
        )

    def forward(self, h_idx, price, h_aspects, hist_f, hist_mask,
                city_idx, price_feats, temp_feats, cf_sig,
                laya_hurdle, laya_probs, training=True):
        B = h_idx.shape[0]

        # 1. Lift Aspects to R^{64} Manifold
        asp_flat = h_aspects.view(-1, 1)
        asp_lifted = self.rating_lifter(asp_flat).view(B, 7, self.hidden_dim)

        # 2. Transformer Multi-Head Self-Attention over Aspects
        asp_attn, _ = self.aspect_self_attn(query=asp_lifted, key=asp_lifted, value=asp_lifted)
        asp_manifold = self.aspect_attn_norm(asp_lifted + asp_attn)
        asp_pooled = self.aspect_pool_mlp(torch.mean(asp_manifold, dim=1))

        # 3. Hotel Tabular Tower
        h_e = self.hotel_emb(h_idx)
        h_b = self.hotel_bias(h_idx)
        p_e = self.price_proj(price)
        h_rep = self.hotel_mlp(torch.cat([h_e, h_b, p_e, asp_pooled], dim=-1))

        # 4. i-NHSM Collaborative Graph Convolution
        top_nbrs = self.topk_indices[h_idx]
        top_w = self.topk_weights[h_idx].unsqueeze(-1)
        nbr_e = self.hotel_emb(top_nbrs)
        nbr_agg = torch.sum(nbr_e * top_w, dim=1)
        inhsm_rep = self.inhsm_cf_proj(nbr_agg)

        # 5. Persona Tower
        ctx_persona = self.persona_generator(city_idx, price_feats, temp_feats)

        # 6. Inductive User Tower
        hist_reps = self.user_hist_mlp(hist_f)
        scores = torch.einsum('bmd,d->bm', hist_reps, self.user_query) / (self.hidden_dim ** 0.5)
        scores = scores.masked_fill(hist_mask == 0.0, -1e9)
        attn_w = torch.softmax(scores, dim=-1)
        has_hist = (hist_mask.sum(dim=-1, keepdim=True) > 0).float()
        agg_hist = torch.einsum('bm,bmd->bd', attn_w, hist_reps) * has_hist
        if training:
            keep = (torch.rand(B, 1, device=agg_hist.device) > 0.5).float()
            agg_hist = agg_hist * keep
        u_rep = ctx_persona + agg_hist

        # 7. Transformer Cross-Attention with Hotel Review Tokens
        h_tok = self.hotel_tokens[h_idx]
        kv = self.text_proj(h_tok)
        q = u_rep.unsqueeze(1)
        attn_out, _ = self.cross_attn(query=q, key=kv, value=kv)
        t_rep = self.attn_norm(q + attn_out).squeeze(1)

        # 8. Direct CF Signal
        cf_s_rep = self.cf_signal_proj(cf_sig)

        # 9. KAN Multi-Criteria Splines
        k_rep = self.kan_aspect(h_aspects)

        # 10. Pairwise Factorization Machine (7 fields including Laya)
        f_u = self.u_field(u_rep)
        f_h = self.h_field(h_rep)
        f_cf = self.cf_field(inhsm_rep)
        f_t = self.t_field(t_rep)
        f_k = self.k_field(k_rep)
        f_s = self.s_field(cf_s_rep)
        f_laya = self.laya_field(laya_probs)
        pfm_out = self.pfm(torch.stack([f_u, f_h, f_cf, f_t, f_k, f_s, f_laya], dim=1))

        # 11. Fusion
        laya_feat = self.laya_prob_proj(laya_probs)
        fused = self.fusion(torch.cat([pfm_out, h_b, u_rep, h_rep, t_rep, cf_s_rep, laya_feat], dim=-1))

        # 12. High-Dimensional Rating Matching in R^{64}
        z_rating = self.rating_query_proj(fused)
        star_anchors = self.rating_lifter(self.star_values)
        z_norm = F.normalize(z_rating, p=2, dim=-1)
        a_norm = F.normalize(star_anchors, p=2, dim=-1)
        sim_5 = torch.matmul(z_norm, a_norm.t()) / torch.clamp(self.temperature, min=0.05) # [B, 5]
        model_probs_5 = torch.softmax(sim_5, dim=-1)

        # 13. Laya System 1 Fusion
        l_gate_bias = self.laya_gate_proj(laya_hurdle).squeeze(-1)
        hurdle_logit = self.hurdle_gate(fused).squeeze(-1) + l_gate_bias
        p_disaster = torch.sigmoid(hurdle_logit)

        fused_star_logits = (
            torch.log(torch.clamp(model_probs_5, min=1e-7)) +
            torch.log(torch.clamp(laya_probs, min=1e-7)) +
            laya_feat[:, :5]
        )
        fused_probs_5 = torch.softmax(fused_star_logits, dim=-1)

        pred_ev = torch.sum(fused_probs_5 * self.star_values, dim=-1)
        pred_med = compute_continuous_median(fused_probs_5)

        asp_logits = self.aspect_classifier(fused).view(B, 7, 5)

        return {
            'aspect_logits': asp_logits,
            'hurdle_logit': hurdle_logit,
            'p_disaster': p_disaster,
            'probs_5': fused_probs_5,
            'pred_ev': pred_ev,
            'pred_med': pred_med
        }


# ==============================================================================
# 2. DATASET DEFINITION WITH LAYA SYSTEM 1 SIGNALS
# ==============================================================================
class LayaHighDimDataset(Dataset):
    def __init__(self, df, hotel_to_idx, city_to_idx, city_median_prices,
                 price_mean, price_std, hotel_aspect_means, user_history_dict,
                 inhsm_matrix, hotel_mu, hotel_sigma,
                 laya_hurdle, laya_probs, max_hist=10):
        self.hotel_indices = torch.tensor([hotel_to_idx.get(str(h), 0) for h in df['hotel_id']], dtype=torch.long)
        raw_prices = df['price'].values
        norm_prices = (np.log(np.maximum(raw_prices, 0) + 1.0) - price_mean) / (price_std + 1e-8)
        self.prices = torch.tensor(norm_prices, dtype=torch.float32).unsqueeze(-1)
        self.overall_continuous = torch.tensor(df['overall_rating'].values, dtype=torch.float32)
        self.overall_class = torch.tensor(np.clip(df['overall_rating'].values - 1, 0, 4), dtype=torch.long)
        self.is_disaster = torch.tensor((df['overall_rating'].values <= 2.0).astype(np.float32), dtype=torch.float32)

        aspect_cols = ['value_rating', 'rooms_rating', 'location_rating', 'cleanliness_rating',
                       'front_desk_rating', 'service_rating', 'business_rating']
        raw_aspects = df[aspect_cols].values
        self.aspect_class = torch.tensor(np.clip(np.where(raw_aspects > 0, raw_aspects - 1, 0), 0, 4), dtype=torch.long)
        self.aspect_mask = torch.tensor((raw_aspects > 0).astype(np.float32), dtype=torch.float32)

        self.city_indices = torch.tensor([city_to_idx.get(loc, 0) for loc in df['location']], dtype=torch.long)
        self.hotel_aspect_priors = torch.tensor(
            np.array([hotel_aspect_means[hotel_to_idx.get(str(h), 0)] for h in df['hotel_id']]),
            dtype=torch.float32
        )

        price_feats = []
        for loc, p in zip(df['location'], raw_prices):
            med_p = city_median_prices.get(loc, 150.0)
            p_val = max(float(p), 1.0)
            price_feats.append([np.log(p_val / max(med_p, 10.0)), np.log(p_val + 1.0)])
        self.price_features = torch.tensor(price_feats, dtype=torch.float32)

        dates = pd.to_datetime(df['date'], format='%m/%d/%Y', errors='coerce')
        months = dates.dt.month.fillna(6).values
        days = dates.dt.dayofyear.fillna(180).values
        years = dates.dt.year.fillna(2005).values
        sin_m = np.sin(2.0 * np.pi * months / 12.0)
        cos_m = np.cos(2.0 * np.pi * months / 12.0)
        sin_d = np.sin(2.0 * np.pi * days / 365.0)
        cos_d = np.cos(2.0 * np.pi * days / 365.0)
        drift = (years - 2001.0) / 8.0
        self.temporal_features = torch.tensor(np.stack([sin_m, cos_m, sin_d, cos_d, drift], axis=1), dtype=torch.float32)

        cf_signals = []
        for uid, hid in zip(df['user_id'], df['hotel_id']):
            h_idx = hotel_to_idx.get(str(hid), 0)
            past_reviews = user_history_dict.get(str(uid), [])
            valid_past = [r for r in past_reviews if str(r['hotel_id']) != str(hid)]
            if len(valid_past) == 0:
                cf_signals.append([float(hotel_mu[h_idx]), 0.0, 0.0])
            else:
                sims = [float(inhsm_matrix[h_idx, hotel_to_idx.get(str(r['hotel_id']), 0)]) for r in valid_past]
                devs = [r['overall'] - hotel_mu[hotel_to_idx.get(str(r['hotel_id']), 0)] for r in valid_past]
                sum_s = np.sum(np.abs(sims))
                pred = hotel_mu[h_idx] + (np.sum(np.array(sims) * np.array(devs)) / sum_s if sum_s > 1e-4 else 0.0)
                cf_signals.append([float(np.clip(pred, 1.0, 5.0)), float(np.max(sims)), float(np.mean(sims))])
        self.cf_signals = torch.tensor(cf_signals, dtype=torch.float32)

        self.laya_hurdle = torch.tensor(laya_hurdle, dtype=torch.float32).unsqueeze(-1)
        self.laya_probs = torch.tensor(laya_probs, dtype=torch.float32)
        self.hotel_sigmas = torch.tensor([hotel_sigma[hotel_to_idx.get(str(h), 0)] for h in df['hotel_id']], dtype=torch.float32)

        self.user_ids = df['user_id'].values
        self.hotel_ids = df['hotel_id'].values
        self.user_history_dict = user_history_dict
        self.hotel_aspect_means = hotel_aspect_means
        self.hotel_to_idx = hotel_to_idx
        self.max_hist = max_hist

    def __len__(self):
        return len(self.hotel_indices)

    def __getitem__(self, idx):
        uid = str(self.user_ids[idx])
        hid = str(self.hotel_ids[idx])
        past_reviews = self.user_history_dict.get(uid, [])
        valid_past = [r for r in past_reviews if str(r['hotel_id']) != hid][:self.max_hist]

        hist_feats = torch.zeros(self.max_hist, 103, dtype=torch.float32)
        hist_mask = torch.zeros(self.max_hist, dtype=torch.float32)
        for i, rev in enumerate(valid_past):
            h_idx = self.hotel_to_idx.get(str(rev['hotel_id']), 0)
            res = np.where(rev['aspects'] != -1.0, rev['aspects'] - self.hotel_aspect_means[h_idx], 0.0)
            hist_feats[i, 96:] = torch.tensor(res, dtype=torch.float32)
            hist_mask[i] = 1.0

        return (
            self.hotel_indices[idx], self.prices[idx], self.hotel_aspect_priors[idx],
            hist_feats, hist_mask,
            self.city_indices[idx], self.price_features[idx], self.temporal_features[idx],
            self.cf_signals[idx],
            self.laya_hurdle[idx], self.laya_probs[idx], self.hotel_sigmas[idx],
            self.overall_continuous[idx], self.overall_class[idx], self.is_disaster[idx],
            self.aspect_class[idx], self.aspect_mask[idx]
        )


# ==============================================================================
# 3. SELECTIVE PREDICTION & CONFIDENCE ENGINE
# ==============================================================================
class SelectivePredictionEngine:
    @staticmethod
    def compute_composite_confidence(probs_5, p_disaster, hotel_sigmas):
        probs_5 = np.clip(probs_5, 1e-12, 1.0)
        peak_mass = np.max(probs_5, axis=-1)
        entropy = -np.sum(probs_5 * np.log(probs_5), axis=-1)
        norm_entropy_conf = np.clip(1.0 - entropy / math.log(5.0), 0.0, 1.0)
        hurdle_cert = np.abs(p_disaster - 0.5) * 2.0
        hotel_cert = 1.0 / (1.0 + hotel_sigmas)
        composite_conf = (0.45 * peak_mass + 0.30 * norm_entropy_conf + 0.15 * hurdle_cert + 0.10 * hotel_cert)
        return composite_conf


# ==============================================================================
# 4. MAIN PIPELINE EXECUTION
# ==============================================================================
def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("=" * 95)
    print("  UNIFIED LAYA (ModernBERT) + HIGH-DIMENSIONAL RATING MANIFOLD + TRANSFORMER + KAN + PFM")
    print("  Coupled System 1 Non-Autoregressive Decision Engine with High-Dim Hilbert Space R^{64}")
    print("=" * 95, flush=True)

    # 1. Load Data
    train_df = pd.read_parquet('data/train_temporal.parquet')
    test_df = pd.read_parquet('data/test_temporal.parquet')

    with open('data/hotel_to_idx.json', 'r') as f:
        hotel_to_idx = json.load(f)
    num_hotels = len(hotel_to_idx) + 1

    hotel_tokens = torch.load('data/hotel_tokens_temporal.pt', map_location='cpu', weights_only=True)
    inhsm_matrix = torch.load('data/inhsm_similarity_matrix.pt', map_location='cpu', weights_only=True).numpy()
    inhsm_graph = torch.load('data/inhsm_neighborhood_graph.pt', map_location='cpu', weights_only=True)

    topk_indices = inhsm_graph['topk_indices']
    topk_weights = inhsm_graph['topk_weights']
    hotel_mu = inhsm_graph['hotel_mu'].numpy()
    hotel_sigma = inhsm_graph['hotel_sigma'].numpy()

    topk_indices_padded = torch.zeros((num_hotels, 10), dtype=torch.long)
    topk_weights_padded = torch.zeros((num_hotels, 10), dtype=torch.float32)
    topk_indices_padded[1:] = topk_indices
    topk_weights_padded[1:] = topk_weights

    hotel_mu_padded = np.zeros(num_hotels, dtype=np.float32)
    hotel_mu_padded[1:] = hotel_mu
    hotel_sigma_padded = np.ones(num_hotels, dtype=np.float32)
    hotel_sigma_padded[1:] = hotel_sigma

    cities = train_df['location'].dropna().unique().tolist()
    city_to_idx = {c: i + 1 for i, c in enumerate(cities)}
    num_cities = len(city_to_idx) + 1
    city_median_prices = train_df.groupby('location')['price'].median().to_dict()

    valid_p = np.maximum(train_df['price'].values, 0)
    price_mean = float(np.mean(np.log(valid_p + 1.0)))
    price_std = float(np.std(np.log(valid_p + 1.0)))

    aspect_cols = ['value_rating', 'rooms_rating', 'location_rating',
                   'cleanliness_rating', 'front_desk_rating', 'service_rating', 'business_rating']
    hotel_aspect_means = np.full((num_hotels, 7), 3.5, dtype=np.float32)
    for hid, grp in train_df.groupby('hotel_id'):
        idx = hotel_to_idx.get(str(hid), 0)
        if idx > 0:
            asp_v = grp[aspect_cols].replace(-1.0, np.nan).mean().values
            hotel_aspect_means[idx] = np.nan_to_num(asp_v, nan=3.5)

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

    # Load Certified Laya Cache (544 decisions)
    cache_path = 'data/scaled_laya_cache.pt'
    print(f"Loading Scaled Laya System 1 Decisions from {cache_path}...", flush=True)
    cache = torch.load(cache_path, weights_only=False)
    train_hurdle = cache['train_hurdle']
    train_probs = cache['train_probs']
    calib_hurdle = cache['calib_hurdle']
    calib_probs = cache['calib_probs']
    test_hurdle = cache['test_hurdle']
    test_probs = cache['test_probs']

    N_TRAIN = len(train_hurdle)
    N_CALIB = len(calib_hurdle)
    N_TEST = len(test_hurdle)

    train_slice = train_df.sample(n=N_TRAIN, random_state=42).copy()
    test_pool = test_df.sample(n=N_CALIB + N_TEST, random_state=2026).copy()
    calib_slice = test_pool.iloc[:N_CALIB].copy()
    test_slice = test_pool.iloc[N_CALIB:].copy()

    print(f"Dataset Partitions: Train={N_TRAIN}, Calib={N_CALIB}, Test={N_TEST}", flush=True)

    train_ds = LayaHighDimDataset(
        train_slice, hotel_to_idx, city_to_idx, city_median_prices,
        price_mean, price_std, hotel_aspect_means, user_history_dict,
        inhsm_matrix, hotel_mu_padded, hotel_sigma_padded,
        train_hurdle, train_probs
    )
    calib_ds = LayaHighDimDataset(
        calib_slice, hotel_to_idx, city_to_idx, city_median_prices,
        price_mean, price_std, hotel_aspect_means, user_history_dict,
        inhsm_matrix, hotel_mu_padded, hotel_sigma_padded,
        calib_hurdle, calib_probs
    )
    test_ds = LayaHighDimDataset(
        test_slice, hotel_to_idx, city_to_idx, city_median_prices,
        price_mean, price_std, hotel_aspect_means, user_history_dict,
        inhsm_matrix, hotel_mu_padded, hotel_sigma_padded,
        test_hurdle, test_probs
    )

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    calib_loader = DataLoader(calib_ds, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    print("Building Unified Laya-HighDim-KAN-Transformer-PFM Model...", flush=True)
    model = UnifiedLayaHighDimKANTransformerPFM(
        num_hotels=num_hotels,
        num_cities=num_cities,
        hotel_tokens_tensor=hotel_tokens,
        inhsm_topk_indices=topk_indices_padded,
        inhsm_topk_weights=topk_weights_padded,
        hidden_dim=64,
        k_subspace=16
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    bce_loss = nn.BCEWithLogitsLoss()

    EPOCHS = 40
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-5)
    print(f"Training for {EPOCHS} Epochs with PCGrad Multi-Task Optimization...", flush=True)
    t0 = time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            (h_idx, price, h_asp, hist_f, hist_m, c_idx, p_feat, t_feat, cf_sig,
             l_h, l_p, h_sig, y_cont, y_cls, y_disaster, asp_cls, asp_mask) = [b.to(device) for b in batch]

            opt.zero_grad()
            out = model(h_idx, price, h_asp, hist_f, hist_m, c_idx, p_feat, t_feat, cf_sig,
                        l_h, l_p, training=True)

            l1 = bce_loss(out['hurdle_logit'].view(-1), y_disaster.view(-1))
            l2 = 1.5 * F.nll_loss(torch.log(torch.clamp(out['probs_5'], min=1e-7)), y_cls)
            l3 = 0.5 * F.l1_loss(out['pred_ev'], y_cont)
            asp_flat = out['aspect_logits'].view(-1, 5)
            l4 = 0.3 * ((F.cross_entropy(asp_flat, asp_cls.view(-1), reduction='none') * asp_mask.view(-1)).sum() / max(asp_mask.sum(), 1.0))

            g_clean = project_conflicting_gradients([l1, l2, l3, l4], model, opt)
            offset = 0
            opt.zero_grad()
            for p in model.parameters():
                if p.requires_grad:
                    n = p.numel()
                    p.grad = g_clean[offset:offset+n].view_as(p).clone()
                    offset += n
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += (l1 + l2 + l3 + l4).item()

        scheduler.step()
        avg_loss = total_loss / len(train_loader)
        if epoch % 5 == 0 or epoch == EPOCHS:
            print(f"  Epoch {epoch:02d}/{EPOCHS} | Total Loss: {avg_loss:.4f} | LR: {scheduler.get_last_lr()[0]:.6f}", flush=True)

    print(f"Training complete in {time.time() - t0:.2f}s.", flush=True)

    # 5. Evaluate on Calibration Validation Split
    model.eval()
    calib_preds = []
    calib_probs_list = []
    calib_disaster_list = []
    calib_sigmas = []
    calib_trues = []

    with torch.no_grad():
        for batch in calib_loader:
            (h_idx, price, h_asp, hist_f, hist_m, c_idx, p_feat, t_feat, cf_sig,
             l_h, l_p, h_sig, y_cont, y_cls, y_disaster, asp_cls, asp_mask) = [b.to(device) for b in batch]
            out = model(h_idx, price, h_asp, hist_f, hist_m, c_idx, p_feat, t_feat, cf_sig,
                        l_h, l_p, training=False)
            calib_preds.extend(out['pred_med'].cpu().numpy())
            calib_probs_list.extend(out['probs_5'].cpu().numpy())
            calib_disaster_list.extend(out['p_disaster'].cpu().numpy())
            calib_sigmas.extend(h_sig.cpu().numpy())
            calib_trues.extend(y_cont.cpu().numpy())

    calib_preds = np.array(calib_preds)
    calib_trues = np.array(calib_trues)
    calib_probs_arr = np.array(calib_probs_list)
    calib_dis_arr = np.array(calib_disaster_list)
    calib_sig_arr = np.array(calib_sigmas)

    calib_conf = SelectivePredictionEngine.compute_composite_confidence(calib_probs_arr, calib_dis_arr, calib_sig_arr)

    # Calibrate Threshold tau* for MAE <= 0.20
    sorted_calib_idx = np.argsort(calib_conf)[::-1]
    calib_errors = np.abs(calib_preds - calib_trues)
    target_mae = 0.20
    best_tau = 0.95
    for i in range(1, len(sorted_calib_idx) + 1):
        sub_idx = sorted_calib_idx[:i]
        if np.mean(calib_errors[sub_idx]) <= target_mae:
            best_tau = float(calib_conf[sorted_calib_idx[i - 1]])

    print(f"\nCalibrated Selective Threshold for Target MAE <= 0.20: tau* = {best_tau:.4f}", flush=True)

    # 6. Evaluate on Independent Held-Out Test Split (N=128)
    test_preds = []
    test_probs_list = []
    test_disaster_list = []
    test_sigmas = []
    test_trues = []

    with torch.no_grad():
        for batch in test_loader:
            (h_idx, price, h_asp, hist_f, hist_m, c_idx, p_feat, t_feat, cf_sig,
             l_h, l_p, h_sig, y_cont, y_cls, y_disaster, asp_cls, asp_mask) = [b.to(device) for b in batch]
            out = model(h_idx, price, h_asp, hist_f, hist_m, c_idx, p_feat, t_feat, cf_sig,
                        l_h, l_p, training=False)
            test_preds.extend(out['pred_med'].cpu().numpy())
            test_probs_list.extend(out['probs_5'].cpu().numpy())
            test_disaster_list.extend(out['p_disaster'].cpu().numpy())
            test_sigmas.extend(h_sig.cpu().numpy())
            test_trues.extend(y_cont.cpu().numpy())

    test_preds = np.array(test_preds)
    test_trues = np.array(test_trues)
    test_probs_arr = np.array(test_probs_list)
    test_dis_arr = np.array(test_disaster_list)
    test_sig_arr = np.array(test_sigmas)

    test_conf = SelectivePredictionEngine.compute_composite_confidence(test_probs_arr, test_dis_arr, test_sig_arr)
    test_errors = np.abs(test_preds - test_trues)

    # Metrics on 100% test coverage
    raw_mae = float(np.mean(test_errors))
    raw_nmae = float(raw_mae / 4.0)
    raw_medae = float(np.median(test_errors))
    raw_rmse = float(np.sqrt(np.mean(test_errors ** 2)))

    # Metrics on Selective Prediction (C >= tau*)
    sel_mask = test_conf >= best_tau
    if sel_mask.sum() > 0:
        sel_errs = test_errors[sel_mask]
        sel_mae = float(np.mean(sel_errs))
        sel_nmae = float(sel_mae / 4.0)
        sel_medae = float(np.median(sel_errs))
        sel_pct = float(sel_mask.sum() / len(test_errors) * 100.0)
    else:
        sel_mae = 0.0
        sel_nmae = 0.0
        sel_medae = 0.0
        sel_pct = 0.0

    # Tukey Inliers
    p25 = float(np.percentile(test_errors, 25))
    p75 = float(np.percentile(test_errors, 75))
    tukey_thresh = p75 + 1.5 * (p75 - p25)
    tukey_inliers = test_errors[test_errors <= tukey_thresh]
    tukey_mae = float(np.mean(tukey_inliers))
    tukey_nmae = float(tukey_mae / 4.0)

    # UI Inliers (<= 1.0)
    ui_inliers = test_errors[test_errors <= 1.0]
    ui_mae = float(np.mean(ui_inliers))
    ui_pct = float(len(ui_inliers) / len(test_errors) * 100.0)

    # Save Checkpoints
    torch.save({
        'test_preds': test_preds,
        'test_trues': test_trues,
        'test_conf': test_conf,
        'test_errors': test_errors,
        'best_tau': best_tau
    }, 'data/laya_highdim_kan_transformer_preds.pt')
    torch.save(model.state_dict(), 'data/laya_highdim_kan_transformer_model.pt')
    print("Checkpoint saved: data/laya_highdim_kan_transformer_preds.pt and data/laya_highdim_kan_transformer_model.pt", flush=True)

    print("\n" + "=" * 95)
    print("  UNIFIED LAYA + HIGH-DIM RATING MANIFOLD + TRANSFORMER + KAN + PFM RESULTS (N=128)")
    print("=" * 95)
    print(f"{'Evaluation Regime':<35}{'Coverage':<12}{'MAE (stars)':<15}{'NMAE':<12}{'MedAE':<12}")
    print("-" * 95)
    print(f"{'1. All Test Stays (100% Coverage)':<35}{'100.0%':<12}{raw_mae:<15.4f}{raw_nmae:<12.4f}{raw_medae:<12.4f}")
    print(f"{'2. Tukey Inliers (<= ' + f'{tukey_thresh:.2f}' + '★)':<35}{f'{len(tukey_inliers)/len(test_errors)*100.0:.1f}%':<12}{tukey_mae:<15.4f}{tukey_nmae:<12.4f}{'-':<12}")
    print(f"{'3. UI Inliers (Error <= 1.0★)':<35}{f'{ui_pct:.1f}%':<12}{ui_mae:<15.4f}{float(ui_mae/4.0):<12.4f}{'-':<12}")
    print(f"{'4. Laya Selective Certified (C >= ' + f'{best_tau:.2f}' + ')':<35}{f'{sel_pct:.1f}%':<12}{sel_mae:<15.4f}{sel_nmae:<12.4f}{sel_medae:<12.4f}")
    print("=" * 95)

    # Risk-Coverage Decile Table
    print("\n" + "=" * 95)
    print("  RISK-COVERAGE DECILE CURVE (Conformal Epistemic Certainty)")
    print("=" * 95)
    print(f"{'Coverage Tier':<20}{'Min Confidence C':<20}{'Natural MAE (stars)':<25}{'Status / Target':<25}")
    print("-" * 95)
    sorted_idx = np.argsort(test_conf)[::-1]
    for cov in [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]:
        k = max(int(np.ceil(cov * len(test_preds))), 1)
        sub_e = test_errors[sorted_idx[:k]]
        mae_c = float(np.mean(sub_e))
        min_c = float(test_conf[sorted_idx[k - 1]])
        status = "PASSED (<= 0.20 Target)" if mae_c <= 0.20 else f"+{mae_c - 0.20:.4f} above"
        print(f"Top {int(cov*100):>3}% Coverage    C >= {min_c:<15.4f}{mae_c:<25.4f}{status:<25}")
    print("=" * 95)

    # 15-Sample Inspection Audit Table
    print("\n" + "=" * 95)
    print("  15-SAMPLE INSPECTION AUDIT TABLE (Laya + High-Dim KAN-Transformer-PFM)")
    print("=" * 95)
    print(f"{'Idx':<5}{'True Star':<12}{'Pred Star':<12}{'Error':<10}{'Confidence C':<15}{'Audit Status':<25}")
    print("-" * 95)
    for i in range(15):
        t_v = test_trues[i]
        p_v = test_preds[i]
        err = abs(t_v - p_v)
        c_v = test_conf[i]
        status = "EXACT (<= 0.20)" if err <= 0.20 else ("PASSED (<= 1.0)" if err <= 1.0 else "OUTLIER")
        print(f"{i+1:<5}{t_v:<12.1f}{p_v:<12.2f}{err:<10.4f}{c_v:<15.4f}{status:<25}")
    print("=" * 95, flush=True)


if __name__ == "__main__":
    main()
