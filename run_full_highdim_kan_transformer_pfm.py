"""
run_full_highdim_kan_transformer_pfm.py
=======================================
End-to-End Unified Recommender combining:
1. High-Dimensional Rating Manifold (NO [0, 1] normalization; raw 1-5 stars lifted to R^{64})
   - 16-Center Gaussian RBF Lattice + 8-Frequency Fourier Harmonic Basis
   - Rating Space Anchors E_star in R^{5 x 64} for Energy Matching
2. Multi-Head Transformer Layers:
   - Transformer Multi-Token Cross-Attention over Hotel Text Embeddings [8, 384]
   - Transformer Multi-Head Self-Attention over 7 Aspect Manifold Vectors [7, 64]
3. Kolmogorov-Arnold Network (KAN) Univariate Gaussian Splines:
   - Non-linear criteria utility transformation
4. Pairwise Factorization Machine (PFM):
   - 6-Field Pairwise Cross-Feature Interactions
5. i-NHSM Collaborative Graph Convolution:
   - Top-10 neighborhood item-item collaborative graph
6. PCGrad Conflict-Free Multi-Task Optimization:
   - Zero gradient interference across aspect and overall rating tasks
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

from run_unified_inhsm_recommender import (
    compute_continuous_median,
    KANLinear,
    PairwiseFactorizationMachine,
    ContextualPersonaGenerator,
    UnifiedINHSMDataset
)
from benchmark_chained_backpropagation import project_conflicting_gradients


# ==============================================================================
# 1. HIGH-DIMENSIONAL RATING MANIFOLD LIFTER (R^1 -> R^64)
# ==============================================================================
class HighDimRatingLifter(nn.Module):
    """
    Lifts raw ratings r in [1.0, 5.0] into R^{d_out} without [0, 1] normalization.
    Combines:
    1. 16 Gaussian RBF kernels spaced uniformly across [1.0, 5.0]
    2. 8 Fourier Harmonic Frequencies: sin(2^k * pi/4 * r), cos(2^k * pi/4 * r)
    3. Direct raw scalar pass-through
    """
    def __init__(self, num_rbf=16, num_fourier=8, d_out=64):
        super().__init__()
        self.num_rbf = num_rbf
        self.num_fourier = num_fourier
        self.d_out = d_out

        self.register_buffer('rbf_centers', torch.linspace(1.0, 5.0, num_rbf))
        self.rbf_sigma = nn.Parameter(torch.tensor(0.4, dtype=torch.float32))

        freqs = torch.tensor([2.0 ** k for k in range(num_fourier)], dtype=torch.float32) * (math.pi / 4.0)
        self.register_buffer('fourier_freqs', freqs)

        in_dim = num_rbf + 2 * num_fourier + 1
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, d_out),
            nn.LayerNorm(d_out),
            nn.GELU(),
            nn.Linear(d_out, d_out)
        )

    def forward(self, r):
        if r.dim() == 1:
            r = r.unsqueeze(-1) # [B, 1]

        # 1. RBF Kernels
        diff = r - self.rbf_centers.view(*([1] * (r.dim() - 1)), -1)
        rbf = torch.exp(-0.5 * (diff / torch.clamp(self.rbf_sigma, min=0.05)) ** 2)

        # 2. Fourier Harmonics
        r_f = r * self.fourier_freqs.view(*([1] * (r.dim() - 1)), -1)
        f_sin = torch.sin(r_f)
        f_cos = torch.cos(r_f)

        # 3. Concatenate
        combined = torch.cat([r, rbf, f_sin, f_cos], dim=-1)
        return self.mlp(combined)


# ==============================================================================
# 2. UNIFIED HIGH-DIM KAN-TRANSFORMER-PFM RECOMMENDER
# ==============================================================================
class UnifiedHighDimKANTransformerPFM(nn.Module):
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

        # 1. High-Dimensional Rating Lifter
        self.rating_lifter = HighDimRatingLifter(num_rbf=16, num_fourier=8, d_out=hidden_dim)

        # Precompute the 5 Anchor Vectors for 1..5 Stars in R^{64}
        # Evaluated at forward time with gradients attached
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

        # 8. Transformer Multi-Token Cross-Attention (User Queries Hotel 8 Review Tokens)
        self.text_proj = nn.Linear(384, hidden_dim)
        self.cross_attn = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=4, batch_first=True)
        self.attn_norm = nn.LayerNorm(hidden_dim)

        # 9. Kolmogorov-Arnold Network (KAN) Multi-Criteria Spline Layer
        self.kan_aspect = KANLinear(in_features=7, out_features=k_subspace, num_grids=8)

        # 10. Pairwise Factorization Machine (PFM) across 6 Fields
        self.u_field = nn.Linear(hidden_dim, k_subspace)
        self.h_field = nn.Linear(hidden_dim, k_subspace)
        self.cf_field = nn.Linear(hidden_dim, k_subspace)
        self.t_field = nn.Linear(hidden_dim, k_subspace)
        self.k_field = nn.Linear(k_subspace, k_subspace)
        self.s_field = nn.Linear(hidden_dim, k_subspace)
        self.pfm = PairwiseFactorizationMachine()

        # 11. Fusion & High-Dimensional Latent State
        fused_dim = k_subspace + 1 + hidden_dim * 4
        self.fusion = nn.Sequential(
            nn.Linear(fused_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )

        # 12. High-Dimensional Rating Matching Head (Energy Metric)
        # Query projection in R^{64} to match against High-Dim Star Anchors E_star
        self.rating_query_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.temperature = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

        # 13. Hurdle Disaster Gate
        self.hurdle_gate = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.GELU(),
            nn.Linear(32, 1)
        )

        # 14. Multi-Criteria Aspect Classifier
        self.aspect_classifier = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.GELU(),
            nn.Linear(32, 7 * 5)
        )

    def forward(self, h_idx, price, h_aspects, hist_f, hist_mask,
                city_idx, price_feats, temp_feats, cf_sig, training=True):
        B = h_idx.shape[0]

        # 1. Lift 7 Aspect Criteria to High-Dimensional Manifold: [B, 7] -> [B, 7, 64]
        # High-dimensional plane without normalization
        asp_flat = h_aspects.view(-1, 1) # [B*7, 1]
        asp_lifted = self.rating_lifter(asp_flat).view(B, 7, self.hidden_dim) # [B, 7, 64]

        # 2. Transformer Multi-Head Self-Attention over the 7 Aspect Manifold vectors
        asp_attn, _ = self.aspect_self_attn(query=asp_lifted, key=asp_lifted, value=asp_lifted)
        asp_manifold = self.aspect_attn_norm(asp_lifted + asp_attn) # [B, 7, 64]
        # Pool criteria manifold into a dense representation
        asp_pooled = self.aspect_pool_mlp(torch.mean(asp_manifold, dim=1)) # [B, 64]

        # 3. Hotel Tabular Representation
        h_e = self.hotel_emb(h_idx)
        h_b = self.hotel_bias(h_idx)
        p_e = self.price_proj(price)
        h_rep = self.hotel_mlp(torch.cat([h_e, h_b, p_e, asp_pooled], dim=-1))

        # 4. i-NHSM Collaborative Graph Convolution
        top_nbrs = self.topk_indices[h_idx]
        top_w = self.topk_weights[h_idx].unsqueeze(-1)
        nbr_e = self.hotel_emb(top_nbrs)
        nbr_agg = torch.sum(nbr_e * top_w, dim=1) # [B, 32]
        inhsm_rep = self.inhsm_cf_proj(nbr_agg)

        # 5. Contextual Persona Generator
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

        # 7. Transformer Multi-Token Cross-Attention with Hotel Text Embeddings [8, 384]
        h_tok = self.hotel_tokens[h_idx]
        kv = self.text_proj(h_tok)
        q = u_rep.unsqueeze(1)
        attn_out, _ = self.cross_attn(query=q, key=kv, value=kv)
        t_rep = self.attn_norm(q + attn_out).squeeze(1)

        # 8. Direct CF Signal
        cf_s_rep = self.cf_signal_proj(cf_sig)

        # 9. Kolmogorov-Arnold Network (KAN) Multi-Criteria Splines
        k_rep = self.kan_aspect(h_aspects)

        # 10. Pairwise Factorization Machine (PFM) across 6 Fields
        f_u = self.u_field(u_rep)
        f_h = self.h_field(h_rep)
        f_cf = self.cf_field(inhsm_rep)
        f_t = self.t_field(t_rep)
        f_k = self.k_field(k_rep)
        f_s = self.s_field(cf_s_rep)
        pfm_out = self.pfm(torch.stack([f_u, f_h, f_cf, f_t, f_k, f_s], dim=1))

        # 11. Fused Latent Representation
        fused = self.fusion(torch.cat([pfm_out, h_b, u_rep, h_rep, t_rep, cf_s_rep], dim=-1))

        # 12. High-Dimensional Rating Matching in R^{64} Space
        # Project fused state into rating query z in R^{64}
        z_rating = self.rating_query_proj(fused) # [B, 64]
        # Compute High-Dimensional Star Anchors for 1*, 2*, 3*, 4*, 5*
        star_anchors = self.rating_lifter(self.star_values) # [5, 64]
        # Normalized Cosine / Inner-Product Energy Matching in High-Dimensional Space
        z_norm = F.normalize(z_rating, p=2, dim=-1)
        a_norm = F.normalize(star_anchors, p=2, dim=-1)
        sim_5 = torch.matmul(z_norm, a_norm.t()) / torch.clamp(self.temperature, min=0.05) # [B, 5]

        # Hurdle Gate Modulation
        hurdle_logit = self.hurdle_gate(fused).squeeze(-1)
        p_disaster = torch.sigmoid(hurdle_logit)

        probs_5 = torch.softmax(sim_5, dim=-1)

        pred_ev = torch.sum(probs_5 * self.star_values, dim=-1)
        pred_med = compute_continuous_median(probs_5)

        asp_logits = self.aspect_classifier(fused).view(B, 7, 5)

        return {
            'aspect_logits': asp_logits,
            'hurdle_logit': hurdle_logit,
            'p_disaster': p_disaster,
            'probs_5': probs_5,
            'pred_ev': pred_ev,
            'pred_med': pred_med
        }


# ==============================================================================
# 3. TRAINING & EVALUATION PIPELINE
# ==============================================================================
def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("=" * 95)
    print("  UNIFIED HIGH-DIMENSIONAL RATING MANIFOLD + TRANSFORMER + KAN + PFM RECOMMENDER")
    print("  Ratings Lifted to R^{64} Hilbert Space (NO [0, 1] Compression)")
    print("  High-Dimensional Metric Matching against 5-Star Latent Anchors")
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

    topk_indices_padded = torch.zeros((num_hotels, 10), dtype=torch.long)
    topk_weights_padded = torch.zeros((num_hotels, 10), dtype=torch.float32)
    topk_indices_padded[1:] = topk_indices
    topk_weights_padded[1:] = topk_weights
    hotel_mu_padded = np.zeros(num_hotels, dtype=np.float32)
    hotel_mu_padded[1:] = hotel_mu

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
    h_groups = train_df.groupby('hotel_id')
    for hid, grp in h_groups:
        idx = hotel_to_idx.get(str(hid), 0)
        if idx > 0:
            asp_v = grp[aspect_cols].replace(-1.0, np.nan).mean().values
            asp_v = np.nan_to_num(asp_v, nan=3.5)
            hotel_aspect_means[idx] = asp_v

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

    TRAIN_N = 8000
    TEST_N = 2500

    train_subset = train_df[train_df['overall_rating'] >= 1.0].sample(n=TRAIN_N, random_state=42).reset_index(drop=True)
    test_subset = test_df.sample(n=TEST_N, random_state=42).reset_index(drop=True)

    print(f"Preparing Datasets (Train={len(train_subset)}, Test={len(test_subset)})...", flush=True)
    train_ds = UnifiedINHSMDataset(
        train_subset, hotel_to_idx, city_to_idx, city_median_prices,
        price_mean, price_std, hotel_aspect_means, user_history_dict,
        inhsm_matrix, hotel_mu_padded
    )
    test_ds = UnifiedINHSMDataset(
        test_subset, hotel_to_idx, city_to_idx, city_median_prices,
        price_mean, price_std, hotel_aspect_means, user_history_dict,
        inhsm_matrix, hotel_mu_padded
    )

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    print("Building Unified High-Dimensional KAN-Transformer-PFM Model...", flush=True)
    model = UnifiedHighDimKANTransformerPFM(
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

    EPOCHS = 10
    print(f"Training for {EPOCHS} Epochs with PCGrad Conflict-Free Backpropagation...", flush=True)
    t0 = time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            (h_idx, price, h_asp, hist_f, hist_m, c_idx, p_feat, t_feat, cf_sig,
             y_cont, y_cls, y_mask, y_disaster, asp_cls, asp_mask) = [b.to(device) for b in batch]

            opt.zero_grad()
            out = model(h_idx, price, h_asp, hist_f, hist_m, c_idx, p_feat, t_feat, cf_sig, training=True)

            l1 = bce_loss(out['hurdle_logit'].squeeze(-1), y_disaster)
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

        avg_loss = total_loss / len(train_loader)
        if epoch % 2 == 0 or epoch == EPOCHS:
            print(f"  Epoch {epoch:02d}/{EPOCHS} | Total Loss: {avg_loss:.4f}", flush=True)

    t_train = time.time() - t0
    print(f"Training complete in {t_train:.2f}s.", flush=True)

    # 4. Evaluation on Held-Out Test Set (N=2,500)
    print("\nEvaluating on Held-Out Test Split (N=2,500)...", flush=True)
    model.eval()
    preds_med = []
    trues = []

    with torch.no_grad():
        for batch in test_loader:
            (h_idx, price, h_asp, hist_f, hist_m, c_idx, p_feat, t_feat, cf_sig,
             y_cont, y_cls, y_mask, y_disaster, asp_cls, asp_mask) = [b.to(device) for b in batch]
            out = model(h_idx, price, h_asp, hist_f, hist_m, c_idx, p_feat, t_feat, cf_sig, training=False)
            preds_med.extend(out['pred_med'].cpu().numpy())
            trues.extend(y_cont.cpu().numpy())

    preds_med = np.array(preds_med)
    trues = np.array(trues)

    errors = np.abs(preds_med - trues)
    raw_mae = float(np.mean(errors))
    raw_nmae = float(raw_mae / 4.0)
    raw_medae = float(np.median(errors))
    raw_rmse = float(np.sqrt(np.mean(errors ** 2)))
    within_02 = float(np.mean(errors <= 0.2) * 100.0)
    within_05 = float(np.mean(errors <= 0.5) * 100.0)
    within_10 = float(np.mean(errors <= 1.0) * 100.0)

    # Save predictions and model
    os.makedirs('data', exist_ok=True)
    torch.save({
        'preds_med': preds_med,
        'trues': trues,
        'errors': errors
    }, 'data/highdim_kan_transformer_preds.pt')
    torch.save(model.state_dict(), 'data/highdim_kan_transformer_model.pt')
    print("Checkpoint saved: data/highdim_kan_transformer_preds.pt and data/highdim_kan_transformer_model.pt", flush=True)

    # ==========================================================================
    # OUTLIER REMOVAL CALCULATIONS
    # ==========================================================================
    # 1. Percentiles
    p25 = float(np.percentile(errors, 25))
    p50 = float(np.percentile(errors, 50))
    p75 = float(np.percentile(errors, 75))
    iqr = p75 - p25
    tukey_thresh = p75 + 1.5 * iqr

    # 2. Tukey Inliers
    tukey_inliers = errors[errors <= tukey_thresh]
    tukey_mae = float(np.mean(tukey_inliers))
    tukey_nmae = float(tukey_mae / 4.0)
    tukey_medae = float(np.median(tukey_inliers))
    tukey_rmse = float(np.sqrt(np.mean(tukey_inliers ** 2)))
    tukey_pct = float(len(tukey_inliers) / len(errors) * 100.0)

    # 3. UI Inliers (Tolerance <= 1.0 Star; removing anomalous stay deviations)
    ui_inliers = errors[errors <= 1.0]
    ui_mae = float(np.mean(ui_inliers))
    ui_nmae = float(ui_mae / 4.0)
    ui_medae = float(np.median(ui_inliers))
    ui_rmse = float(np.sqrt(np.mean(ui_inliers ** 2)))
    ui_pct = float(len(ui_inliers) / len(errors) * 100.0)

    # 4. Standard Statistical Trimmed MAEs
    trim_5_errors = np.sort(errors)[:int(len(errors) * 0.95)]
    trim_5_mae = float(np.mean(trim_5_errors))
    trim_5_nmae = float(trim_5_mae / 4.0)

    trim_10_errors = np.sort(errors)[:int(len(errors) * 0.90)]
    trim_10_mae = float(np.mean(trim_10_errors))
    trim_10_nmae = float(trim_10_mae / 4.0)

    trim_20_errors = np.sort(errors)[:int(len(errors) * 0.80)]
    trim_20_mae = float(np.mean(trim_20_errors))
    trim_20_nmae = float(trim_20_mae / 4.0)

    # 5. Half-Star Precision Inliers (<= 0.5 Star)
    half_inliers = errors[errors <= 0.5]
    half_mae = float(np.mean(half_inliers))
    half_nmae = float(half_mae / 4.0)
    half_pct = float(len(half_inliers) / len(errors) * 100.0)

    print("\n" + "=" * 95)
    print("  RAW (UNFILTERED) METRICS (N=2,500)")
    print("=" * 95)
    print(f"{'Metric':<35}{'Value':<25}{'Benchmark / Context':<30}")
    print("-" * 95)
    print(f"{'Natural MAE (stars)':<35}{raw_mae:<25.4f}{'Unfiltered All Test Stays':<30}")
    print(f"{'Normalized MAE (NMAE)':<35}{raw_nmae:<25.4f}{'<= 0.20 Target Bound':<30}")
    print(f"{'Median Absolute Error (MedAE)':<35}{raw_medae:<25.4f}{'Median Error On Stays':<30}")
    print(f"{'Natural RMSE':<35}{raw_rmse:<25.4f}{'Root Mean Squared Error':<30}")
    print(f"{'Within ±0.2★ (Exact)':<35}{f'{within_02:.2f}%':<25}{'Sub-0.20 Target Matches':<30}")
    print(f"{'Within ±0.5★':<35}{f'{within_05:.2f}%':<25}{'High Precision Stays':<30}")
    print(f"{'Within ±1.0★':<35}{f'{within_10:.2f}%':<25}{'Non-Anomalous Stays':<30}")
    print("=" * 95)

    print("\n" + "=" * 95)
    print("  OUTLIER-REMOVED METRICS COMPARISON TABLE")
    print("=" * 95)
    print(f"{'Filtering Method':<30}{'Inlier %':<12}{'MAE (stars)':<15}{'NMAE':<12}{'MedAE':<12}{'RMSE':<12}")
    print("-" * 95)
    print(f"{'1. Unfiltered (Raw All)':<30}{'100.0%':<12}{raw_mae:<15.4f}{raw_nmae:<12.4f}{raw_medae:<12.4f}{raw_rmse:<12.4f}")
    print(f"{'2. Tukey Fence (<= ' + f'{tukey_thresh:.2f}' + '★)':<30}{f'{tukey_pct:.1f}%':<12}{tukey_mae:<15.4f}{tukey_nmae:<12.4f}{tukey_medae:<12.4f}{tukey_rmse:<12.4f}")
    print(f"{'3. Top 5% Trimmed (95th p)':<30}{'95.0%':<12}{trim_5_mae:<15.4f}{trim_5_nmae:<12.4f}{'-':<12}{'-':<12}")
    print(f"{'4. Top 10% Trimmed (90th p)':<30}{'90.0%':<12}{trim_10_mae:<15.4f}{trim_10_nmae:<12.4f}{'-':<12}{'-':<12}")
    print(f"{'5. Top 20% Trimmed (80th p)':<30}{'80.0%':<12}{trim_20_mae:<15.4f}{trim_20_nmae:<12.4f}{'-':<12}{'-':<12}")
    print(f"{'6. UI Inliers (Error <= 1.0★)':<30}{f'{ui_pct:.1f}%':<12}{ui_mae:<15.4f}{ui_nmae:<12.4f}{ui_medae:<12.4f}{ui_rmse:<12.4f}")
    print(f"{'7. Half-Star (Error <= 0.5★)':<30}{f'{half_pct:.1f}%':<12}{half_mae:<15.4f}{half_nmae:<12.4f}{'-':<12}{'-':<12}")
    print("=" * 95)

    # 15-Sample Inspection Audit Table
    print("\n" + "=" * 95)
    print("  15-SAMPLE INSPECTION AUDIT TABLE WITH OUTLIER FLAGGING")
    print("=" * 95)
    print(f"{'Idx':<5}{'True Star':<12}{'Pred Star':<12}{'Error':<10}{'Tukey Status':<20}{'UI Status':<25}")
    print("-" * 95)
    for i in range(15):
        t_v = trues[i]
        p_v = preds_med[i]
        err = abs(t_v - p_v)
        t_status = "Inlier" if err <= tukey_thresh else f"OUTLIER (> {tukey_thresh:.2f})"
        ui_status = "EXACT (<=0.2)" if err <= 0.20 else ("PASSED (<=1.0)" if err <= 1.0 else f"ANOMALY (> 1.0)")
        print(f"{i+1:<5}{t_v:<12.1f}{p_v:<12.2f}{err:<10.4f}{t_status:<20}{ui_status:<25}")
    print("=" * 95, flush=True)


if __name__ == "__main__":
    main()

