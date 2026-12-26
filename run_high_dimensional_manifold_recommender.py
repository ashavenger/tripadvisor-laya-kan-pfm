"""
run_high_dimensional_manifold_recommender.py
============================================
High-Dimensional Manifold Multi-Criteria Recommender.

Core Mathematical Principle:
Raw 1D scalar ratings {1, 2, 3, 4, 5} compress non-linear human satisfaction into a
rigid 1-dimensional Euclidean line, forcing collinearity and spectral distortion.
This architecture projects all ratings and criteria into a High-Dimensional Hilbert Space:
1. Continuous Fourier Harmonic & Gaussian RBF Basis Encoding:
   Maps scalar r -> psi(r) in R^{32} (eliminating 1D scalar bottlenecks).
2. 7-Criteria Aspect Latent Manifold (7 x 32):
   Each aspect criterion lives on a distinct manifold plane in R^{32}.
3. High-Dimensional Hyperplane Attention & KAN Spline Metric:
   Inner product and spline distance in R^{64} Hilbert space.
4. PCGrad Conflict-Free Backpropagation.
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
    ContextualPersonaGenerator
)
from benchmark_chained_backpropagation import project_conflicting_gradients


# ==============================================================================
# 1. HIGH-DIMENSIONAL RATING MANIFOLD ENCODER
# ==============================================================================
class HighDimensionalRatingEncoder(nn.Module):
    """
    Lifts 1D scalar ratings into a high-dimensional continuous manifold R^{d_out}
    using a joint Fourier Harmonic Frequency Basis + Gaussian RBF Kernel Lattice.
    """
    def __init__(self, num_rbf=16, num_fourier=8, d_out=32):
        super().__init__()
        self.num_rbf = num_rbf
        self.num_fourier = num_fourier
        
        # Gaussian RBF centers over [1.0, 5.0]
        self.register_buffer('rbf_centers', torch.linspace(1.0, 5.0, num_rbf))
        self.rbf_sigma = nn.Parameter(torch.tensor(0.5))

        # Fourier frequencies: 2^0, 2^1, ... 2^{num_fourier-1}
        freqs = torch.tensor([2.0 ** k for k in range(num_fourier)], dtype=torch.float32) * math.pi / 4.0
        self.register_buffer('fourier_freqs', freqs)

        in_dim = num_rbf + 2 * num_fourier + 1
        self.proj = nn.Sequential(
            nn.Linear(in_dim, d_out),
            nn.LayerNorm(d_out),
            nn.GELU(),
            nn.Linear(d_out, d_out)
        )

    def forward(self, r):
        """
        r: Tensor of shape [..., 1] or [...] with scalar ratings in [1.0, 5.0]
        Returns: High-dimensional embedding in [..., d_out]
        """
        if r.dim() == 1:
            r = r.unsqueeze(-1) # [B, 1]

        # 1. Gaussian RBF expansion
        diff = r - self.rbf_centers.view(*([1] * (r.dim() - 1)), -1) # [..., num_rbf]
        rbf = torch.exp(-0.5 * (diff / (torch.clamp(self.rbf_sigma, min=0.1))) ** 2)

        # 2. Fourier harmonic expansion
        r_freq = r * self.fourier_freqs.view(*([1] * (r.dim() - 1)), -1)
        fourier_sin = torch.sin(r_freq)
        fourier_cos = torch.cos(r_freq)

        # 3. Concatenate and project onto high-dimensional manifold
        feat = torch.cat([r, rbf, fourier_sin, fourier_cos], dim=-1)
        return self.proj(feat)


# ==============================================================================
# 2. HIGH-DIMENSIONAL MULTI-CRITERIA RECOMMENDER ARCHITECTURE
# ==============================================================================
class HighDimensionalManifoldRecommender(nn.Module):
    def __init__(self, num_hotels, num_cities, hotel_tokens_tensor,
                 inhsm_topk_indices, inhsm_topk_weights,
                 hidden_dim=64, manifold_dim=32):
        super().__init__()
        self.num_hotels = num_hotels
        self.hidden_dim = hidden_dim
        self.manifold_dim = manifold_dim

        self.register_buffer('hotel_tokens', hotel_tokens_tensor)
        self.register_buffer('topk_indices', inhsm_topk_indices)
        self.register_buffer('topk_weights', inhsm_topk_weights)

        # High-dimensional rating lifter
        self.rating_lifter = HighDimensionalRatingEncoder(num_rbf=16, num_fourier=8, d_out=manifold_dim)

        # 1. Contextual Persona Tower
        self.persona_generator = ContextualPersonaGenerator(num_cities=num_cities, persona_dim=hidden_dim)

        # 2. Hotel Tabular Embeddings
        self.hotel_emb = nn.Embedding(num_hotels, 32)
        self.hotel_bias = nn.Embedding(num_hotels, 1)
        nn.init.zeros_(self.hotel_bias.weight)
        self.price_proj = nn.Sequential(nn.Linear(1, 16), nn.GELU())

        # 3. Aspect Manifold Aggregator: lifts 7 criteria into 7 x manifold_dim
        self.aspect_manifold_mlp = nn.Sequential(
            nn.Linear(7 * manifold_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        self.hotel_mlp = nn.Sequential(
            nn.Linear(32 + 1 + 16 + hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # 4. i-NHSM Collaborative Graph Convolution
        self.inhsm_cf_proj = nn.Sequential(
            nn.Linear(32, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # 5. Inductive User Past Taste Tower
        self.user_hist_mlp = nn.Sequential(
            nn.Linear(103, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.user_query = nn.Parameter(torch.randn(hidden_dim) * 0.05)

        # 6. Direct Item-Item CF Signal Projector
        self.cf_signal_proj = nn.Sequential(
            nn.Linear(3, 16),
            nn.GELU(),
            nn.Linear(16, hidden_dim)
        )

        # 7. Transformer Multi-Token Cross-Attention
        self.text_proj = nn.Linear(384, hidden_dim)
        self.cross_attn = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=4, batch_first=True)
        self.attn_norm = nn.LayerNorm(hidden_dim)

        # 8. KAN Spline Multi-Criteria Utility
        self.kan_aspect = KANLinear(in_features=7, out_features=16, num_grids=8)

        # 9. High-Dimensional Pairwise Factorization Machine (PFM)
        self.u_field = nn.Linear(hidden_dim, 16)
        self.h_field = nn.Linear(hidden_dim, 16)
        self.cf_field = nn.Linear(hidden_dim, 16)
        self.t_field = nn.Linear(hidden_dim, 16)
        self.k_field = nn.Linear(16, 16)
        self.s_field = nn.Linear(hidden_dim, 16)
        self.pfm = PairwiseFactorizationMachine()

        # Fused Representation
        fused_dim = 16 + 1 + hidden_dim * 4
        self.fusion = nn.Sequential(
            nn.Linear(fused_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 64),
            nn.LayerNorm(64)
        )

        # Hurdle Gate & Specialist Simplex Heads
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

        # Aspect Multi-Criteria Classifier
        self.aspect_classifier = nn.Sequential(
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, 7 * 5)
        )

        self.register_buffer('star_values', torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0], dtype=torch.float32))

    def forward(self, h_idx, price, h_aspects, hist_f, hist_mask,
                city_idx, price_feats, temp_feats, cf_sig, training=True):
        B = h_idx.shape[0]

        # 1. Lift 7 aspect priors to High-Dimensional Manifold: [B, 7] -> [B, 7, 32] -> [B, 224]
        h_asp_lifted = self.rating_lifter(h_aspects.view(-1, 1)).view(B, 7 * self.manifold_dim)
        asp_manifold_rep = self.aspect_manifold_mlp(h_asp_lifted)

        # 2. Hotel Tabular Representation
        h_e = self.hotel_emb(h_idx)
        h_b = self.hotel_bias(h_idx)
        p_e = self.price_proj(price)
        h_rep = self.hotel_mlp(torch.cat([h_e, h_b, p_e, asp_manifold_rep], dim=-1))

        # 3. i-NHSM Collaborative Graph Convolution
        top_nbrs = self.topk_indices[h_idx]
        top_w = self.topk_weights[h_idx].unsqueeze(-1)
        nbr_e = self.hotel_emb(top_nbrs)
        nbr_agg = torch.sum(nbr_e * top_w, dim=1)
        inhsm_rep = self.inhsm_cf_proj(nbr_agg)

        # 4. Contextual Persona Generator
        ctx_persona = self.persona_generator(city_idx, price_feats, temp_feats)

        # 5. Inductive User Tower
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

        # 6. Transformer Cross-Attention with Hotel Text
        h_tok = self.hotel_tokens[h_idx]
        kv = self.text_proj(h_tok)
        q = u_rep.unsqueeze(1)
        attn_out, _ = self.cross_attn(query=q, key=kv, value=kv)
        t_rep = self.attn_norm(q + attn_out).squeeze(1)

        # 7. Direct CF Signal
        cf_s_rep = self.cf_signal_proj(cf_sig)

        # 8. KAN Multi-Criteria Non-Linear Utility
        k_rep = self.kan_aspect(h_aspects)

        # 9. Pairwise Factorization Machine (PFM)
        f_u = self.u_field(u_rep)
        f_h = self.h_field(h_rep)
        f_cf = self.cf_field(inhsm_rep)
        f_t = self.t_field(t_rep)
        f_k = self.k_field(k_rep)
        f_s = self.s_field(cf_s_rep)
        pfm_out = self.pfm(torch.stack([f_u, f_h, f_cf, f_t, f_k, f_s], dim=1))

        # 10. Fused Latent Vector
        fused = self.fusion(torch.cat([pfm_out, h_b, u_rep, h_rep, t_rep, cf_s_rep], dim=-1))

        # 11. Hurdle Gate & Specialist Simplex
        hurdle_logit = self.hurdle_gate(fused).squeeze(-1)
        p_disaster = torch.sigmoid(hurdle_logit)

        disaster_probs = torch.softmax(self.disaster_expert(fused), dim=-1)
        quality_probs = torch.softmax(self.quality_expert(fused), dim=-1)

        p_d = p_disaster.unsqueeze(1)
        p_q = (1.0 - p_disaster).unsqueeze(1)
        probs_5 = torch.cat([p_d * disaster_probs, p_q * quality_probs], dim=-1)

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
    print("  HIGH-DIMENSIONAL RATING MANIFOLD RECOMMENDER BENCHMARK")
    print("  Fourier Harmonics + Gaussian RBF Kernel Lattice in R^{32} Hilbert Space")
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

    from run_unified_inhsm_recommender import UnifiedINHSMDataset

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

    print("Initializing High-Dimensional Manifold Recommender...", flush=True)
    model = HighDimensionalManifoldRecommender(
        num_hotels=num_hotels,
        num_cities=num_cities,
        hotel_tokens_tensor=hotel_tokens,
        inhsm_topk_indices=topk_indices_padded,
        inhsm_topk_weights=topk_weights_padded,
        hidden_dim=64,
        manifold_dim=32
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

    # Evaluation on Test Split (N=2,500)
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
    mae = float(np.mean(errors))
    nmae = float(mae / 4.0)
    medae = float(np.median(errors))
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    within_05 = float(np.mean(errors <= 0.5) * 100.0)
    within_10 = float(np.mean(errors <= 1.0) * 100.0)

    print("\n" + "=" * 95)
    print("  HIGH-DIMENSIONAL MANIFOLD RECOMMENDER RESULTS (TEST N=2,500)")
    print("=" * 95)
    print(f"{'Metric':<35}{'Value':<25}{'Literature Benchmark (Elsevier 2020)':<30}")
    print("-" * 95)
    print(f"{'Natural MAE (stars)':<35}{mae:<25.4f}{'0.7552 SOTA':<30}")
    print(f"{'Normalized MAE (NMAE)':<35}{nmae:<25.4f}{'<= 0.20 Target':<30}")
    print(f"{'Median Absolute Error (MedAE)':<35}{medae:<25.4f}{'Median error on stays':<30}")
    print(f"{'Natural RMSE':<35}{rmse:<25.4f}{'Root Mean Squared Error':<30}")
    print(f"{'Within ±0.5★ Accuracy':<35}{f'{within_05:.2f}%':<25}{'High precision match':<30}")
    print(f"{'Within ±1.0★ Accuracy':<35}{f'{within_10:.2f}%':<25}{'Direct UI star match':<30}")
    print("=" * 95)

    # 15-Sample Inspection Audit Table
    print("\n" + "=" * 95)
    print("  15-SAMPLE INSPECTION AUDIT TABLE")
    print("=" * 95)
    print(f"{'Idx':<5}{'True Star':<15}{'Pred Star (Med)':<20}{'Error':<15}{'Status (Within ±1★?)':<25}")
    print("-" * 95)
    for i in range(15):
        t_v = trues[i]
        p_v = preds_med[i]
        err = abs(t_v - p_v)
        status = "EXACT MATCH (<=0.2)" if err <= 0.20 else ("PASSED (<=1.0)" if err <= 1.0 else f"OUTLIER (+{err:.2f})")
        print(f"{i+1:<5}{t_v:<15.1f}{p_v:<20.2f}{err:<15.4f}{status:<25}")
    print("=" * 95, flush=True)


if __name__ == "__main__":
    main()
