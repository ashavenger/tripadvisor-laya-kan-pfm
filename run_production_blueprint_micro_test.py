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
# 1. KAN LAYER WITH GAUSSIAN RBF SPLINES
# ==============================================================================
class KANLinear(nn.Module):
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
# 2. PAIRWISE FACTORIZATION MACHINE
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
# 3. PRODUCTION BLUEPRINT MODEL ARCHITECTURE
# ==============================================================================
class ProductionBlueprintRecommender(nn.Module):
    def __init__(self, num_hotels, hotel_tokens_tensor, hidden_dim=64, subspace_dim=16):
        super().__init__()
        self.num_hotels = num_hotels
        self.hidden_dim = hidden_dim
        self.subspace_dim = subspace_dim

        self.register_buffer('hotel_tokens', hotel_tokens_tensor)

        # 1. Hotel Modality Tower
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

        # 2. Inductive User Tower
        self.template_u = nn.Parameter(torch.randn(hidden_dim) * 0.05)
        self.user_hist_mlp = nn.Sequential(
            nn.Linear(103, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.user_query = nn.Parameter(torch.randn(hidden_dim) * 0.05)

        # 3. Transformer Multi-Token Cross-Attention
        self.text_proj = nn.Linear(384, hidden_dim)
        self.cross_attn = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=4, batch_first=True)
        self.attn_norm = nn.LayerNorm(hidden_dim)

        # 4. Multi-Criteria 7 Aspect Subspaces
        self.W_u = nn.Parameter(torch.randn(7, hidden_dim, subspace_dim) * 0.05)
        self.W_i = nn.Parameter(torch.randn(7, hidden_dim, subspace_dim) * 0.05)
        self.aspect_classifier = nn.Sequential(
            nn.Linear(subspace_dim, 32),
            nn.GELU(),
            nn.Linear(32, 5)
        )

        # 5. Pairwise Factorization Machine (10 fields)
        self.u_field = nn.Linear(hidden_dim, subspace_dim)
        self.h_field = nn.Linear(hidden_dim, subspace_dim)
        self.t_field = nn.Linear(hidden_dim, subspace_dim)
        self.pfm = PairwiseFactorizationMachine()

        # Fused Feature Projection
        fused_in_dim = subspace_dim + 7 + 1 + hidden_dim # PFM(16) + AspectEV(7) + Bias(1) + AttendedText(64) = 88
        self.feature_proj = nn.Sequential(
            nn.Linear(fused_in_dim, 64),
            nn.LayerNorm(64),
            nn.GELU()
        )

        # 6. Two-Stage Hurdle Decision Engine
        # Stage 1: Disaster Hurdle Gate P(Disaster <= 2 stars)
        self.hurdle_gate = nn.Sequential(
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, 1)
        )

        # Stage 2: Dual KAN Branches
        # Low KAN: Models disaster scale [1.0, 2.5]
        self.kan_low = nn.Sequential(
            KANLinear(64, 32, num_grids=8),
            nn.LayerNorm(32),
            KANLinear(32, 1, num_grids=8)
        )

        # High KAN: Models quality scale [2.5, 5.0]
        self.kan_high = nn.Sequential(
            KANLinear(64, 32, num_grids=8),
            nn.LayerNorm(32),
            KANLinear(32, 1, num_grids=8)
        )

        self.register_buffer('star_values', torch.arange(1.0, 6.0, dtype=torch.float32))

    def forward(self, h_idx, price, h_aspects, hist_f, hist_mask, training=True):
        B = h_idx.shape[0]

        # 1. Hotel Tabular
        h_e = self.hotel_emb(h_idx)
        h_b = self.hotel_bias(h_idx)
        p_e = self.price_proj(price)
        a_e = self.aspect_prior_proj(h_aspects)
        h_rep = self.hotel_mlp(torch.cat([h_e, h_b, p_e, a_e], dim=-1))

        # 2. Inductive User
        hist_reps = self.user_hist_mlp(hist_f)
        scores = torch.einsum('bmd,d->bm', hist_reps, self.user_query) / (self.hidden_dim ** 0.5)
        scores = scores.masked_fill(hist_mask == 0.0, -1e9)
        attn_w = torch.softmax(scores, dim=-1)
        has_hist = (hist_mask.sum(dim=-1, keepdim=True) > 0).float()
        agg_hist = torch.einsum('bm,bmd->bd', attn_w, hist_reps) * has_hist
        if training:
            keep = (torch.rand(B, 1, device=agg_hist.device) > 0.5).float()
            agg_hist = agg_hist * keep
        u_rep = self.template_u.unsqueeze(0) + agg_hist

        # 3. Transformer Cross-Attention
        h_tokens = self.hotel_tokens[h_idx] # [B, 8, 384]
        kv = self.text_proj(h_tokens)
        q = u_rep.unsqueeze(1)
        attn_out, _ = self.cross_attn(query=q, key=kv, value=kv)
        t_rep = self.attn_norm(q + attn_out).squeeze(1) # [B, 64]

        # 4. Multi-Criteria Aspect Prediction (The 0.2871 Golden Bridge)
        u_k = torch.einsum('bd,kdc->bkc', u_rep, self.W_u)
        i_k = torch.einsum('bd,kdc->bkc', h_rep, self.W_i)
        aspect_feats = u_k * i_k # [B, 7, 16]
        aspect_logits = self.aspect_classifier(aspect_feats) # [B, 7, 5]
        aspect_probs = torch.softmax(aspect_logits, dim=-1)
        aspect_ev = torch.sum(aspect_probs * self.star_values.view(1, 1, 5), dim=-1) # [B, 7]

        # 5. PFM Interaction (10 Fields)
        u_f = self.u_field(u_rep).unsqueeze(1)
        h_f = self.h_field(h_rep).unsqueeze(1)
        t_f = self.t_field(t_rep).unsqueeze(1)
        all_fields = torch.cat([u_f, h_f, t_f, aspect_feats], dim=1) # [B, 10, 16]
        pfm_inter = self.pfm(all_fields) # [B, 16]

        # Fused Engine Input
        engine_in = self.feature_proj(torch.cat([pfm_inter, aspect_ev, h_b, t_rep], dim=-1)) # [B, 64]

        # 6. Two-Stage Hurdle Decision Engine
        hurdle_logit = self.hurdle_gate(engine_in).squeeze(-1)
        p_disaster = torch.sigmoid(hurdle_logit) # [B], P(y <= 2)

        # Disaster KAN: scales to [1.0, 2.5]
        raw_low = self.kan_low(engine_in).squeeze(-1)
        pred_low = 1.0 + 1.5 * torch.sigmoid(raw_low) # [1.0, 2.5]

        # Quality KAN: scales to [2.5, 5.0]
        raw_high = self.kan_high(engine_in).squeeze(-1)
        pred_high = 2.5 + 2.5 * torch.sigmoid(raw_high) # [2.5, 5.0]

        # Differentiable Blended Prediction (Direct continuous point estimate)
        pred_final = p_disaster * pred_low + (1.0 - p_disaster) * pred_high

        return {
            'aspect_logits': aspect_logits,
            'aspect_ev': aspect_ev,
            'hurdle_logit': hurdle_logit,
            'p_disaster': p_disaster,
            'pred_low': pred_low,
            'pred_high': pred_high,
            'pred_final': pred_final
        }


# ==============================================================================
# 4. DATASET DEFINITION (ZERO TEMPORAL LEAKAGE)
# ==============================================================================
class BlueprintDataset(Dataset):
    def __init__(self, df, hotel_to_idx, price_mean, price_std, hotel_aspect_means, user_history_dict, max_hist=5):
        self.hotel_indices = torch.tensor([hotel_to_idx.get(h, 0) for h in df['hotel_id']], dtype=torch.long)
        log_prices = np.log(np.maximum(df['price'].values, 0) + 1.0)
        norm_prices = (log_prices - price_mean) / (price_std + 1e-8)
        self.prices = torch.tensor(norm_prices, dtype=torch.float32).unsqueeze(-1)
        raw_overall = df['overall_rating'].values
        self.overall_continuous = torch.tensor(raw_overall, dtype=torch.float32)
        self.overall_mask = torch.tensor((raw_overall >= 1.0).astype(np.float32), dtype=torch.float32)
        self.is_disaster = torch.tensor((raw_overall <= 2.0).astype(np.float32), dtype=torch.float32)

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
            self.overall_continuous[idx], self.overall_mask[idx], self.is_disaster[idx],
            self.aspect_class[idx], self.aspect_mask[idx]
        )


# ==============================================================================
# 5. EXECUTION & EVALUATION
# ==============================================================================
def run_benchmark(train_samples=5000, epochs=10):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("\n" + "=" * 85)
    print(f"  RUNNING PRODUCTION BLUEPRINT MICRO-TEST (N_train={train_samples:,}, Epochs={epochs})")
    print("=" * 85)

    train_df = pd.read_parquet('data/train_temporal.parquet')
    test_df = pd.read_parquet('data/test_temporal.parquet')

    with open('data/hotel_to_idx.json', 'r') as f:
        hotel_to_idx = json.load(f)
    num_hotels = len(hotel_to_idx) + 1
    hotel_tokens = torch.load('data/hotel_tokens_temporal.pt', map_location='cpu', weights_only=True)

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

    # 1. Balanced Star Split (50 per star = 250 total) for direct comparability
    test_star_dfs = []
    for star in [1, 2, 3, 4, 5]:
        sub_s = test_df_copy[test_df_copy['overall_rating'] == star]
        test_star_dfs.append(sub_s.sample(min(50, len(sub_s)), random_state=42))
    test_balanced = pd.concat(test_star_dfs).sample(frac=1.0, random_state=42).reset_index(drop=True)

    # 2. Natural Distribution Split (500 stratified random test samples)
    test_natural = test_df_copy.sample(min(500, len(test_df_copy)), random_state=42).reset_index(drop=True)

    train_mini = train_df[train_df['overall_rating'] >= 1.0].sample(train_samples, random_state=42).reset_index(drop=True)

    log_prices = np.log(np.maximum(train_df['price'].values, 0) + 1.0)
    p_mean, p_std = float(np.mean(log_prices)), float(np.std(log_prices))

    train_ds = BlueprintDataset(train_mini, hotel_to_idx, p_mean, p_std, hotel_aspect_means, user_history_dict, max_hist=5)
    test_bal_ds = BlueprintDataset(test_balanced, hotel_to_idx, p_mean, p_std, hotel_aspect_means, user_history_dict, max_hist=5)
    test_nat_ds = BlueprintDataset(test_natural, hotel_to_idx, p_mean, p_std, hotel_aspect_means, user_history_dict, max_hist=5)

    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
    test_bal_loader = DataLoader(test_bal_ds, batch_size=len(test_balanced), shuffle=False)
    test_nat_loader = DataLoader(test_nat_ds, batch_size=len(test_natural), shuffle=False)

    model = ProductionBlueprintRecommender(
        num_hotels=num_hotels,
        hotel_tokens_tensor=hotel_tokens,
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
            h_idx, p, h_asps, hist_f, hist_mask, y_o_cont, o_mask, is_disaster, y_a_cls, a_mask = [b.to(device) for b in batch]
            preds = model(h_idx, p, h_asps, hist_f, hist_mask, training=True)

            # 1. Direct Differentiable Smooth L1 Loss (Optimizes MAE directly!)
            err = preds['pred_final'] - y_o_cont
            loss_mae = (F.smooth_l1_loss(preds['pred_final'], y_o_cont, reduction='none', beta=0.2) * o_mask).sum() / torch.clamp(o_mask.sum(), min=1.0)

            # 2. Auxiliary 7 Aspect Loss (Forces backbone to anchor in physical criteria)
            B = preds['aspect_logits'].shape[0]
            asp_flat = preds['aspect_logits'].view(B * 7, 5)
            cls_flat = y_a_cls.view(B * 7)
            mask_flat = a_mask.view(B * 7).bool()
            loss_asp = F.cross_entropy(asp_flat[mask_flat], cls_flat[mask_flat]) if mask_flat.sum() > 0 else torch.tensor(0.0, device=device)

            # 3. Stage 1 Hurdle BCE (Cost-sensitive weighted for rare disasters)
            loss_hurdle = F.binary_cross_entropy_with_logits(preds['hurdle_logit'], is_disaster, pos_weight=torch.tensor(3.5, device=device))

            total_loss = loss_mae + 0.3 * loss_asp + 0.3 * loss_hurdle

            optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            tot_loss += total_loss.item()
            n_b += 1

        print(f"Epoch {epoch:02d}/{epochs:02d} | Total Loss: {tot_loss/n_b:.4f}")

    train_time = time.time() - t0
    print(f"\nTraining completed in {train_time:.2f}s.")

    # 1. EVALUATION ON BALANCED TEST SET
    model.eval()
    with torch.no_grad():
        for batch in test_bal_loader:
            h_idx, p, h_asps, hist_f, hist_mask, y_o_cont, o_mask, is_disaster, _, _ = [b.to(device) for b in batch]
            preds = model(h_idx, p, h_asps, hist_f, hist_mask, training=False)
            pred_f = preds['pred_final'].cpu().numpy()
            true_o = y_o_cont.cpu().numpy()

            test_balanced['pred'] = pred_f
            test_balanced['err'] = np.abs(pred_f - true_o)

            def get_bucket(c):
                if c == 0: return '0'
                elif c == 1: return '1'
                elif c <= 4: return '2-4'
                else: return '5+'
            test_balanced['bucket'] = test_balanced['train_count'].apply(get_bucket)

            print("\n" + "=" * 85)
            print("  EVALUATION 1: BALANCED STAR TEST SET (50 per star, N=250)")
            print("=" * 85)
            print(f"{'Star':<6} | {'Count':<6} | {'Mean Pred':<10} | {'MAE':<10} | {'Acc (±0.5)':<12} | {'Acc (±1.0)':<12}")
            print("-" * 85)
            for star in [1, 2, 3, 4, 5]:
                sub = test_balanced[test_balanced['overall_rating'] == star]
                m_p = float(sub['pred'].mean())
                mae_s = float(sub['err'].mean())
                acc_05 = float((sub['err'] <= 0.5).mean() * 100.0)
                acc_10 = float((sub['err'] <= 1.0).mean() * 100.0)
                print(f"{star}★     | {len(sub):<6} | {m_p:<10.2f} | {mae_s:<10.4f} | {acc_05:<11.1f}% | {acc_10:<11.1f}%")

            bal_overall_mae = float(test_balanced['err'].mean())
            print("-" * 85)
            print(f"OVERALL BALANCED TEST MAE: {bal_overall_mae:.4f}")

            print("\n  User History Buckets (Balanced Test):")
            for b in ['0', '1', '2-4', '5+']:
                sub = test_balanced[test_balanced['bucket'] == b]
                b_mae = float(sub['err'].mean()) if len(sub) > 0 else 0.0
                print(f"Bucket {b:<5} (N={len(sub):>3}): MAE = {b_mae:.4f}")

    # 2. EVALUATION ON NATURAL EMPIRICAL TEST SET
    with torch.no_grad():
        for batch in test_nat_loader:
            h_idx, p, h_asps, hist_f, hist_mask, y_o_cont, o_mask, is_disaster, _, _ = [b.to(device) for b in batch]
            preds = model(h_idx, p, h_asps, hist_f, hist_mask, training=False)
            pred_f = preds['pred_final'].cpu().numpy()
            true_o = y_o_cont.cpu().numpy()

            test_natural['pred'] = pred_f
            test_natural['err'] = np.abs(pred_f - true_o)
            test_natural['bucket'] = test_natural['train_count'].apply(get_bucket)

            nat_overall_mae = float(test_natural['err'].mean())
            nat_med_ae = float(test_natural['err'].median())

            print("\n" + "=" * 85)
            print(f"  EVALUATION 2: NATURAL REAL-WORLD TEST SET (N={len(test_natural)})")
            print("=" * 85)
            print(f"OVERALL NATURAL TEST MAE:    {nat_overall_mae:.4f}")
            print(f"MEDIAN ABSOLUTE ERROR (MedAE): {nat_med_ae:.4f}")
            print(f"Percentage Within ±1.0 Star:  {(test_natural['err'] <= 1.0).mean() * 100.0:.2f}%")
            print("-" * 85)

            print("  User History Buckets (Natural Test):")
            for b in ['0', '1', '2-4', '5+']:
                sub = test_natural[test_natural['bucket'] == b]
                b_mae = float(sub['err'].mean()) if len(sub) > 0 else 0.0
                print(f"Bucket {b:<5} (N={len(sub):>3}): MAE = {b_mae:.4f}")

    # 3. 10-SAMPLE AUDIT TABLE
    print("\n" + "=" * 85)
    print("  10-SAMPLE VERIFICATION AUDIT TABLE (Held-Out Temporal Test Samples)")
    print("=" * 85)
    sample_df = test_balanced.head(10)
    print(f"{'Sample #':<10} | {'Hotel ID':<10} | {'User Bucket':<12} | {'True Rating':<12} | {'Pred Rating':<12} | {'Abs Error'}")
    print("-" * 85)
    for i, row in enumerate(sample_df.itertuples()):
        print(f"Sample {i+1:<3} | {row.hotel_id:<10} | Bucket {row.bucket:<5} | {row.overall_rating:<12.1f} | {row.pred:<12.2f} | {row.err:.4f}")
    print("=" * 85)

    return {
        'bal_mae': bal_overall_mae,
        'nat_mae': nat_overall_mae,
        'nat_med_ae': nat_med_ae
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--samples', type=int, default=5000)
    parser.add_argument('--epochs', type=int, default=10)
    args = parser.parse_args()
    run_benchmark(train_samples=args.samples, epochs=args.epochs)
