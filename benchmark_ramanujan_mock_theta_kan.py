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
# 2. RAMANUJAN MOCK-THETA KAN LAYER
# ==============================================================================
class RamanujanMockThetaKANLinear(nn.Module):
    """
    Kolmogorov-Arnold Network Layer parameterized by Ramanujan's Mock Theta Functions.
    Basis: B_n(x; q) = [ q^(n^2) / prod_{k=1}^n (1 + q^k) ] * [ cos(n * pi * tanh(x)) + sin(n * pi * tanh(x)) ]
    Features:
    - Quadratic exponential decay q^(n^2) prevents Gibbs phenomenon ringing.
    - Eulerian q-Pochhammer denominator prevents spectral explosion.
    - Learnable parameter q in (0, 1) per input dimension controls local vs global smoothness.
    """
    def __init__(self, in_features, out_features, num_orders=6):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_orders = num_orders
        
        self.base_linear = nn.Linear(in_features, out_features)
        
        # Learnable q in (0, 1) per input feature
        self.raw_q = nn.Parameter(torch.zeros(in_features) + 0.5)
        
        self.weight_cos = nn.Parameter(torch.randn(out_features, in_features, num_orders) * 0.05)
        self.weight_sin = nn.Parameter(torch.randn(out_features, in_features, num_orders) * 0.05)
        
        n_vals = torch.arange(1, num_orders + 1, dtype=torch.float32)
        self.register_buffer('n_vals', n_vals)
        self.register_buffer('n_sq', n_vals ** 2)

    def forward(self, x):
        base_out = self.base_linear(F.silu(x))
        q = torch.sigmoid(self.raw_q)
        theta = torch.pi * torch.tanh(x)
        
        B, D = x.shape
        K = self.num_orders
        
        log_q = torch.log(q + 1e-8)
        k_indices = torch.arange(1, K + 1, dtype=torch.float32, device=x.device).view(1, K)
        q_powers = torch.pow(q.unsqueeze(1), k_indices)
        log_poch = torch.cumsum(torch.log(1.0 + q_powers + 1e-8), dim=-1)
        
        log_c = self.n_sq.unsqueeze(0) * log_q.unsqueeze(1) - log_poch
        c_coeffs = torch.exp(log_c)
        
        angles = theta.unsqueeze(-1) * self.n_vals.view(1, 1, K)
        harmonics_cos = torch.cos(angles) * c_coeffs.unsqueeze(0)
        harmonics_sin = torch.sin(angles) * c_coeffs.unsqueeze(0)
        
        out_cos = torch.einsum('bdk,odk->bo', harmonics_cos, self.weight_cos)
        out_sin = torch.einsum('bdk,odk->bo', harmonics_sin, self.weight_sin)
        
        return base_out + out_cos + out_sin


# ==============================================================================
# 3. STANDARD GAUSSIAN RBF KAN LAYER (FOR BASELINE COMPARISON)
# ==============================================================================
class GaussianRBFKANLinear(nn.Module):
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
# 4. PAIRWISE FACTORIZATION MACHINE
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
# 5. RECOMMENDER MODEL (CONFIGURABLE: RAMANUJAN vs GAUSSIAN RBF)
# ==============================================================================
class InductiveUserTower(nn.Module):
    def __init__(self, hidden_dim=64, history_dropout=0.5):
        super().__init__()
        self.template_vector = nn.Parameter(torch.randn(hidden_dim) * 0.05)
        in_dim = 103 # dummy h_emb(32) + dummy text(64) + 7 residuals
        self.hist_encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.attn_query = nn.Parameter(torch.randn(hidden_dim) * 0.05)
        self.history_dropout = history_dropout
        self.hidden_dim = hidden_dim

    def forward(self, hist_feats, hist_mask, training=True):
        B, max_h, _ = hist_feats.shape
        hist_reps = self.hist_encoder(hist_feats)
        scores = torch.einsum('bmd,d->bm', hist_reps, self.attn_query) / (self.hidden_dim ** 0.5)
        scores = scores.masked_fill(hist_mask == 0.0, -1e9)
        attn_weights = torch.softmax(scores, dim=-1)
        has_history = (hist_mask.sum(dim=-1, keepdim=True) > 0).float()
        agg_hist = torch.einsum('bm,bmd->bd', attn_weights, hist_reps) * has_history
        if training and self.history_dropout > 0:
            keep = (torch.rand(B, 1, device=agg_hist.device) > self.history_dropout).float()
            agg_hist = agg_hist * keep
        return self.template_vector.unsqueeze(0) + agg_hist


class MultimodalHotelTower(nn.Module):
    def __init__(self, num_hotels, emb_dim=32, hidden_dim=64):
        super().__init__()
        self.hotel_emb = nn.Embedding(num_hotels, emb_dim)
        self.hotel_bias = nn.Embedding(num_hotels, 1)
        nn.init.zeros_(self.hotel_bias.weight)
        self.price_proj = nn.Sequential(nn.Linear(1, 16), nn.GELU())
        self.aspect_prior_proj = nn.Sequential(nn.Linear(7, 16), nn.GELU())

        in_dim = emb_dim + 1 + 16 + 16
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hidden_dim, hidden_dim)
        )

    def forward(self, h_idx, price, h_aspect_priors):
        h_e = self.hotel_emb(h_idx)
        h_b = self.hotel_bias(h_idx)
        p_e = self.price_proj(price)
        a_e = self.aspect_prior_proj(h_aspect_priors)
        x = torch.cat([h_e, h_b, p_e, a_e], dim=-1)
        return self.encoder(x), h_b, h_e


class CrossAttentionFusion(nn.Module):
    def __init__(self, text_token_dim=384, latent_dim=64, num_heads=4):
        super().__init__()
        self.text_proj = nn.Linear(text_token_dim, latent_dim)
        self.cross_attn = nn.MultiheadAttention(embed_dim=latent_dim, num_heads=num_heads, batch_first=True)
        self.norm = nn.LayerNorm(latent_dim)
        self.ffn = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim)
        )
        self.norm2 = nn.LayerNorm(latent_dim)

    def forward(self, u_rep, hotel_tokens):
        q = u_rep.unsqueeze(1)
        kv = self.text_proj(hotel_tokens)
        attn_out, _ = self.cross_attn(query=q, key=kv, value=kv)
        x = self.norm(q + attn_out)
        out = self.norm2(x + self.ffn(x))
        return out.squeeze(1)


class ConfigurableKANRecommender(nn.Module):
    def __init__(self, num_hotels, hotel_tokens_tensor, kan_type='ramanujan', hidden_dim=64, subspace_dim=16, temperature=1.0):
        super().__init__()
        self.kan_type = kan_type
        self.temperature = temperature
        self.subspace_dim = subspace_dim

        self.register_buffer('hotel_tokens', hotel_tokens_tensor)
        self.hotel_tower = MultimodalHotelTower(num_hotels=num_hotels, emb_dim=32, hidden_dim=hidden_dim)
        self.user_tower = InductiveUserTower(hidden_dim=hidden_dim)
        self.cross_attn = CrossAttentionFusion(text_token_dim=384, latent_dim=hidden_dim, num_heads=4)

        # 7 Aspect Subspaces
        self.W_u = nn.Parameter(torch.randn(7, hidden_dim, subspace_dim) * 0.05)
        self.W_i = nn.Parameter(torch.randn(7, hidden_dim, subspace_dim) * 0.05)

        self.aspect_classifier = nn.Sequential(
            nn.Linear(subspace_dim, 32),
            nn.GELU(),
            nn.Linear(32, 5)
        )

        self.u_field = nn.Linear(hidden_dim, subspace_dim)
        self.h_field = nn.Linear(hidden_dim, subspace_dim)
        self.t_field = nn.Linear(hidden_dim, subspace_dim)
        self.pfm = PairwiseFactorizationMachine()

        kan_in_dim = subspace_dim + 7 + subspace_dim + 1 # 16 + 7 + 16 + 1 = 40

        if kan_type == 'ramanujan':
            self.kan1 = RamanujanMockThetaKANLinear(kan_in_dim, 32, num_orders=6)
            self.kan_norm = nn.LayerNorm(32)
            self.kan2 = RamanujanMockThetaKANLinear(32, 5, num_orders=6)
        else: # gaussian_rbf
            self.kan1 = GaussianRBFKANLinear(kan_in_dim, 32, num_grids=8)
            self.kan_norm = nn.LayerNorm(32)
            self.kan2 = GaussianRBFKANLinear(32, 5, num_grids=8)

        self.register_buffer('star_values', torch.arange(1.0, 6.0, dtype=torch.float32))

    def forward(self, h_idx, price, h_aspect_priors, hist_feats, hist_mask, training=True):
        h_rep, h_b, _ = self.hotel_tower(h_idx, price, h_aspect_priors)
        u_rep = self.user_tower(hist_feats, hist_mask, training=training)

        h_tokens = self.hotel_tokens[h_idx]
        t_attended = self.cross_attn(u_rep, h_tokens)

        u_k = torch.einsum('bd,kdc->bkc', u_rep, self.W_u)
        i_k = torch.einsum('bd,kdc->bkc', h_rep, self.W_i)
        aspect_features = u_k * i_k

        aspect_logits = self.aspect_classifier(aspect_features)
        aspect_probs = torch.softmax(aspect_logits, dim=-1)
        aspect_ev = torch.sum(aspect_probs * self.star_values.view(1, 1, 5), dim=-1)

        u_f = self.u_field(u_rep).unsqueeze(1)
        h_f = self.h_field(h_rep).unsqueeze(1)
        t_f = self.t_field(t_attended).unsqueeze(1)
        all_fields = torch.cat([u_f, h_f, t_f, aspect_features], dim=1)
        pfm_inter = self.pfm(all_fields)

        kan_in = torch.cat([pfm_inter, aspect_ev, t_f.squeeze(1), h_b], dim=-1)
        kan_h = self.kan_norm(self.kan1(kan_in))
        energies = self.kan2(kan_h)

        neg_energy = -energies / self.temperature
        probs = torch.softmax(neg_energy, dim=-1)
        overall_ev = torch.sum(probs * self.star_values.view(1, 5), dim=-1)
        overall_median = compute_continuous_median(probs)

        return {
            'aspect_logits': aspect_logits,
            'aspect_probs': aspect_probs,
            'aspect_ev': aspect_ev,
            'energies': energies,
            'overall_probs': probs,
            'overall_ev': overall_ev,
            'overall_median': overall_median
        }

    def compute_energy_matching_loss(self, energies, target_class, overall_mask, gamma=0.3):
        valid = overall_mask.bool()
        if valid.sum() == 0:
            return torch.tensor(0.0, device=energies.device)

        e_v = energies[valid]
        t_v = target_class[valid]
        B_v = e_v.shape[0]

        target_energy = e_v.gather(1, t_v.unsqueeze(1)).squeeze(1)
        stars = self.star_values.to(energies.device).view(1, 5)
        true_stars = (t_v.float() + 1.0).view(B_v, 1)
        dist_margin = gamma * torch.abs(stars - true_stars)

        free_energy = self.temperature * torch.logsumexp((-e_v + dist_margin) / self.temperature, dim=-1)
        return (target_energy + free_energy).mean()


# ==============================================================================
# 6. DATASET DEFINITION
# ==============================================================================
class HybridDataset(Dataset):
    def __init__(self, df, hotel_to_idx, price_mean, price_std, hotel_aspect_means, user_history_dict, max_hist=5):
        self.hotel_indices = torch.tensor([hotel_to_idx.get(h, 0) for h in df['hotel_id']], dtype=torch.long)
        log_prices = np.log(np.maximum(df['price'].values, 0) + 1.0)
        norm_prices = (log_prices - price_mean) / (price_std + 1e-8)
        self.prices = torch.tensor(norm_prices, dtype=torch.float32).unsqueeze(-1)
        raw_overall = df['overall_rating'].values
        self.overall_continuous = torch.tensor(raw_overall, dtype=torch.float32)
        self.overall_mask = torch.tensor((raw_overall >= 1.0).astype(np.float32), dtype=torch.float32)
        self.overall_class = torch.tensor(np.maximum(raw_overall - 1.0, 0.0).astype(np.int64), dtype=torch.long)
        aspect_cols = ['value_rating', 'rooms_rating', 'location_rating', 'cleanliness_rating', 'front_desk_rating', 'service_rating', 'business_rating']
        raw_aspects = df[aspect_cols].values
        self.aspect_continuous = torch.tensor(raw_aspects, dtype=torch.float32)
        self.aspect_mask = torch.tensor((raw_aspects != -1.0).astype(np.float32), dtype=torch.float32)
        self.aspect_class = torch.tensor(np.maximum(raw_aspects - 1.0, 0.0).astype(np.int64), dtype=torch.long)
        self.user_ids = df['user_id'].values
        self.hotel_ids = df['hotel_id'].values
        self.hotel_aspect_priors = torch.tensor([hotel_aspect_means[hotel_to_idx.get(h, 0)] for h in df['hotel_id']], dtype=torch.float32)
        self.max_hist = max_hist
        self.user_history_dict = user_history_dict
        self.hotel_aspect_means = hotel_aspect_means
        self.hotel_to_idx = hotel_to_idx

    def __len__(self):
        return len(self.hotel_indices)

    def __getitem__(self, idx):
        uid = self.user_ids[idx]
        hid = self.hotel_ids[idx]
        past_reviews = self.user_history_dict.get(uid, [])
        valid_past = [r for r in past_reviews if r['hotel_id'] != hid][:self.max_hist]

        hist_feats = torch.zeros(self.max_hist, 103, dtype=torch.float32)
        hist_mask = torch.zeros(self.max_hist, dtype=torch.float32)

        for i, rev in enumerate(valid_past):
            h_idx = self.hotel_to_idx.get(rev['hotel_id'], 0)
            h_mean = self.hotel_aspect_means[h_idx]
            rev_asp = rev['aspects']
            res = np.where(rev_asp != -1.0, rev_asp - h_mean, 0.0)
            hist_feats[i, 96:] = torch.tensor(res, dtype=torch.float32)
            hist_mask[i] = 1.0

        return (
            self.hotel_indices[idx], self.prices[idx], self.hotel_aspect_priors[idx],
            hist_feats, hist_mask,
            self.overall_continuous[idx], self.overall_class[idx], self.overall_mask[idx],
            self.aspect_continuous[idx], self.aspect_class[idx], self.aspect_mask[idx]
        )


# ==============================================================================
# 7. BENCHMARK RUNNER
# ==============================================================================
def train_and_eval(kan_type='ramanujan', epochs=10):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("\n" + "=" * 85)
    print(f"  BENCHMARKING KAN ARCHITECTURE: [{kan_type.upper()}] ({epochs} Epochs)")
    print("=" * 85)

    train_df = pd.read_parquet('data/train_temporal.parquet')
    test_df = pd.read_parquet('data/test_temporal.parquet')

    with open('data/hotel_to_idx.json', 'r') as f:
        hotel_to_idx = json.load(f)
    num_hotels = len(hotel_to_idx) + 1

    hotel_tokens_tensor = torch.load('data/hotel_tokens_temporal.pt', map_location='cpu', weights_only=True)

    aspect_cols = ['value_rating', 'rooms_rating', 'location_rating', 'cleanliness_rating', 'front_desk_rating', 'service_rating', 'business_rating']
    hotel_aspect_means = np.full((num_hotels, 7), 4.0, dtype=np.float32)
    for hid, g in train_df.groupby('hotel_id'):
        if hid in hotel_to_idx:
            h_idx = hotel_to_idx[hid]
            for k, col in enumerate(aspect_cols):
                vals = g[g[col] >= 1.0][col]
                if len(vals) > 0:
                    hotel_aspect_means[h_idx, k] = vals.mean()

    user_history_dict = {}
    for row in train_df[['user_id', 'hotel_id'] + aspect_cols].itertuples(index=False):
        uid = row[0]
        hid = row[1]
        asps = np.array(row[2:], dtype=np.float32)
        if uid not in user_history_dict:
            user_history_dict[uid] = []
        user_history_dict[uid].append({'hotel_id': hid, 'aspects': asps})

    train_counts_per_user = train_df['user_id'].value_counts()
    test_df_copy = test_df[test_df['overall_rating'] >= 1.0].copy()
    test_df_copy['train_count'] = test_df_copy['user_id'].map(train_counts_per_user).fillna(0)

    # Stratified 250 test samples (50 per star)
    test_star_dfs = []
    for star in [1, 2, 3, 4, 5]:
        sub_s = test_df_copy[test_df_copy['overall_rating'] == star]
        test_star_dfs.append(sub_s.sample(min(50, len(sub_s)), random_state=42))
    test_mini = pd.concat(test_star_dfs).sample(frac=1.0, random_state=42).reset_index(drop=True)

    train_mini = train_df.sample(2500, random_state=42).reset_index(drop=True)

    log_prices = np.log(np.maximum(train_df['price'].values, 0) + 1.0)
    p_mean, p_std = float(np.mean(log_prices)), float(np.std(log_prices))

    train_ds = HybridDataset(train_mini, hotel_to_idx, p_mean, p_std, hotel_aspect_means, user_history_dict, max_hist=5)
    test_ds = HybridDataset(test_mini, hotel_to_idx, p_mean, p_std, hotel_aspect_means, user_history_dict, max_hist=5)

    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=len(test_mini), shuffle=False)

    model = ConfigurableKANRecommender(
        num_hotels=num_hotels,
        hotel_tokens_tensor=hotel_tokens_tensor,
        kan_type=kan_type,
        hidden_dim=64,
        subspace_dim=16
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)

    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        tot_loss = 0.0
        n_b = 0
        for batch in train_loader:
            h_idx, p, h_asps, hist_f, hist_mask, y_o_cont, y_o_cls, o_mask, y_a_cont, y_a_cls, a_mask = [b.to(device) for b in batch]
            preds = model(h_idx, p, h_asps, hist_f, hist_mask, training=True)

            B = preds['aspect_logits'].shape[0]
            asp_logits_flat = preds['aspect_logits'].view(B * 7, 5)
            asp_cls_flat = y_a_cls.view(B * 7)
            mask_flat = a_mask.view(B * 7).bool()
            loss_asp = F.cross_entropy(asp_logits_flat[mask_flat], asp_cls_flat[mask_flat]) if mask_flat.sum() > 0 else torch.tensor(0.0, device=device)

            em_loss = model.compute_energy_matching_loss(preds['energies'], y_o_cls, o_mask, gamma=0.3)
            ev_aux = (torch.abs(preds['overall_ev'] - y_o_cont) * o_mask).sum() / torch.clamp(o_mask.sum(), min=1.0)
            loss_total = em_loss + 0.5 * ev_aux + 0.5 * loss_asp

            optimizer.zero_grad()
            loss_total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            tot_loss += loss_total.item()
            n_b += 1

        print(f"Epoch {epoch:02d}/{epochs:02d} | Loss: {tot_loss/n_b:.4f}")

    train_time = time.time() - t0
    print(f"Training completed in {train_time:.2f}s.")

    # Evaluate
    model.eval()
    with torch.no_grad():
        for batch in test_loader:
            h_idx, p, h_asps, hist_f, hist_mask, y_o_cont, y_o_cls, o_mask, y_a_cont, y_a_cls, a_mask = [b.to(device) for b in batch]
            preds = model(h_idx, p, h_asps, hist_f, hist_mask, training=False)
            pred_med = preds['overall_median'].cpu().numpy()
            pred_ev = preds['overall_ev'].cpu().numpy()
            true_o = y_o_cont.cpu().numpy()

            test_mini['pred_med'] = pred_med
            test_mini['pred_ev'] = pred_ev
            test_mini['err_med'] = np.abs(pred_med - true_o)
            test_mini['err_ev'] = np.abs(pred_ev - true_o)

            def get_bucket(c):
                if c == 0: return '0'
                elif c == 1: return '1'
                elif c <= 4: return '2-4'
                else: return '5+'
            test_mini['bucket'] = test_mini['train_count'].apply(get_bucket)

            print(f"\n" + "-" * 85)
            print(f"  PER-STAR EVALUATION BREAKDOWN: [{kan_type.upper()}]")
            print("-" * 85)
            print(f"{'Star':<6} | {'Count':<6} | {'Mean Pred':<10} | {'Med MAE':<10} | {'EV MAE':<10} | {'Acc (±0.5)':<12} | {'Acc (±1.0)':<12}")
            print("-" * 85)

            star_results = {}
            for star in [1, 2, 3, 4, 5]:
                sub = test_mini[test_mini['overall_rating'] == star]
                count = len(sub)
                mean_p = float(sub['pred_med'].mean())
                med_mae = float(sub['err_med'].mean())
                ev_mae = float(sub['err_ev'].mean())
                acc_05 = float((sub['err_med'] <= 0.5).mean() * 100.0)
                acc_10 = float((sub['err_med'] <= 1.0).mean() * 100.0)
                star_results[star] = {
                    'count': count, 'mean_p': mean_p, 'med_mae': med_mae, 'ev_mae': ev_mae,
                    'acc_05': acc_05, 'acc_10': acc_10
                }
                print(f"{star}★     | {count:<6} | {mean_p:<10.2f} | {med_mae:<10.4f} | {ev_mae:<10.4f} | {acc_05:<11.1f}% | {acc_10:<11.1f}%")

            print("-" * 85)
            print(f"  USER HISTORY BUCKET BREAKDOWN: [{kan_type.upper()}]")
            print("-" * 85)
            bucket_results = {}
            for b in ['0', '1', '2-4', '5+']:
                sub = test_mini[test_mini['bucket'] == b]
                b_med = float(sub['err_med'].mean()) if len(sub) > 0 else 0.0
                b_ev = float(sub['err_ev'].mean()) if len(sub) > 0 else 0.0
                bucket_results[b] = {'count': len(sub), 'med_mae': b_med, 'ev_mae': b_ev}
                print(f"Bucket {b:<5} (N={len(sub):>3}): Median MAE = {b_med:.4f} | EV MAE = {b_ev:.4f}")

            overall_med_mae = float(test_mini['err_med'].mean())
            overall_ev_mae = float(test_mini['err_ev'].mean())
            print(f"\nOVERALL TEST MAE: Median = {overall_med_mae:.4f} | EV = {overall_ev_mae:.4f}")
            print("=" * 85)

            return {
                'kan_type': kan_type,
                'overall_med': overall_med_mae,
                'overall_ev': overall_ev_mae,
                'train_time': train_time,
                'star_results': star_results,
                'bucket_results': bucket_results,
                'test_mini': test_mini
            }


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--kan_type', type=str, default='all', choices=['gaussian_rbf', 'ramanujan', 'all'])
    parser.add_argument('--epochs', type=int, default=10)
    args = parser.parse_args()

    if args.kan_type == 'all':
        types = ['gaussian_rbf', 'ramanujan']
        all_res = []
        for t in types:
            res = train_and_eval(t, epochs=args.epochs)
            all_res.append(res)

        print("\n\n" + "#" * 85)
        print("  HEAD-TO-HEAD COMPARISON: GAUSSIAN RBF KAN vs RAMANUJAN MOCK-THETA KAN")
        print("#" * 85)
        print(f"{'KAN Spline Basis':<24} | {'1★ MAE':<8} | {'2★ MAE':<8} | {'3★ MAE':<8} | {'4★ MAE':<8} | {'5★ MAE':<8} | {'OVERALL MAE'}")
        print("-" * 85)
        for r in all_res:
            s = r['star_results']
            print(f"{r['kan_type']:<24} | {s[1]['med_mae']:<8.4f} | {s[2]['med_mae']:<8.4f} | {s[3]['med_mae']:<8.4f} | {s[4]['med_mae']:<8.4f} | {s[5]['med_mae']:<8.4f} | {r['overall_med']:.4f}")
        print("#" * 85)

        # Print audit table for Ramanujan
        print("\n" + "=" * 85)
        print("  RAMANUJAN MOCK-THETA KAN: 10-SAMPLE UNCHEATED AUDIT TABLE")
        print("=" * 85)
        sample_df = all_res[1]['test_mini'].head(10)
        print(f"{'Sample #':<10} | {'Hotel ID':<10} | {'User Bucket':<12} | {'True Rating':<12} | {'Pred Rating':<12} | {'Abs Error'}")
        print("-" * 85)
        for i, row in enumerate(sample_df.itertuples()):
            print(f"Sample {i+1:<3} | {row.hotel_id:<10} | Bucket {row.bucket:<5} | {row.overall_rating:<12.1f} | {row.pred_med:<12.2f} | {row.err_med:.4f}")
        print("=" * 85)
    else:
        train_and_eval(args.kan_type, epochs=args.epochs)
