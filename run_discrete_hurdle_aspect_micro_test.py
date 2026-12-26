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
# 1. CONTINUOUS MEDIAN PREDICTOR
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
# 3. DISCRETE HURDLE PROBABILITY + MULTI-CRITERIA RECOMMENDER
# ==============================================================================
class DiscreteHurdleAspectRecommender(nn.Module):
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
            nn.Linear(fused_in_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 64),
            nn.LayerNorm(64)
        )

        # 6. Discrete Hurdle Engine (Option A with Probability Masses)
        # Stage 1: Disaster Hurdle Gate P(Disaster <= 2 stars)
        self.hurdle_gate = nn.Sequential(
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, 1)
        )

        # Stage 2: Specialist Branches (Logits over subsets of stars)
        self.disaster_expert = nn.Sequential(
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, 2) # Stars 1 and 2
        )

        self.quality_expert = nn.Sequential(
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, 3) # Stars 3, 4, 5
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
        h_tokens = self.hotel_tokens[h_idx]
        kv = self.text_proj(h_tokens)
        q = u_rep.unsqueeze(1)
        attn_out, _ = self.cross_attn(query=q, key=kv, value=kv)
        t_rep = self.attn_norm(q + attn_out).squeeze(1)

        # 4. Multi-Criteria Aspect Prediction (0.2871 Golden Bridge)
        u_k = torch.einsum('bd,kdc->bkc', u_rep, self.W_u)
        i_k = torch.einsum('bd,kdc->bkc', h_rep, self.W_i)
        aspect_feats = u_k * i_k # [B, 7, 16]
        aspect_logits = self.aspect_classifier(aspect_feats) # [B, 7, 5]
        aspect_probs = torch.softmax(aspect_logits, dim=-1)
        aspect_ev = torch.sum(aspect_probs * self.star_values.view(1, 1, 5), dim=-1) # [B, 7]

        # 5. PFM Interaction
        u_f = self.u_field(u_rep).unsqueeze(1)
        h_f = self.h_field(h_rep).unsqueeze(1)
        t_f = self.t_field(t_rep).unsqueeze(1)
        all_fields = torch.cat([u_f, h_f, t_f, aspect_feats], dim=1) # [B, 10, 16]
        pfm_inter = self.pfm(all_fields) # [B, 16]

        # Fused Feature Representation
        engine_in = self.feature_proj(torch.cat([pfm_inter, aspect_ev, h_b, t_rep], dim=-1)) # [B, 64]

        # 6. Discrete Hurdle Probability Engine
        hurdle_logit = self.hurdle_gate(engine_in).squeeze(-1) # [B]
        p_disaster = torch.sigmoid(hurdle_logit) # P(y <= 2)

        disaster_logits = self.disaster_expert(engine_in) # [B, 2]
        disaster_probs = torch.softmax(disaster_logits, dim=-1) # P(1|D), P(2|D)

        quality_logits = self.quality_expert(engine_in) # [B, 3]
        quality_probs = torch.softmax(quality_logits, dim=-1) # P(3|Q), P(4|Q), P(5|Q)

        # Exact Discrete Joint Probability Distribution across 5 Stars
        p_d = p_disaster.unsqueeze(1)
        p_q = (1.0 - p_disaster).unsqueeze(1)

        probs_1_2 = p_d * disaster_probs # [B, 2]
        probs_3_5 = p_q * quality_probs  # [B, 3]
        probs_5 = torch.cat([probs_1_2, probs_3_5], dim=-1) # [B, 5]

        # Expected Value and Bayes-Optimal Continuous Median
        pred_ev = torch.sum(probs_5 * self.star_values.view(1, 5), dim=-1)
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
# 4. DATASET DEFINITION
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
        self.overall_class = torch.tensor(np.maximum(raw_overall - 1.0, 0.0).astype(np.int64), dtype=torch.long)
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
            self.overall_continuous[idx], self.overall_class[idx], self.overall_mask[idx], self.is_disaster[idx],
            self.aspect_class[idx], self.aspect_mask[idx]
        )


# ==============================================================================
# 5. EXECUTION & EVALUATION
# ==============================================================================
def run_benchmark(train_samples=5000, epochs=10):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("\n" + "=" * 85)
    print(f"  DISCRETE HURDLE PROBABILITY + MULTI-CRITERIA RECOMMENDER (N={train_samples:,}, Epochs={epochs})")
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

    # Balanced Star Split (50 per star = 250 total)
    test_star_dfs = []
    for star in [1, 2, 3, 4, 5]:
        sub_s = test_df_copy[test_df_copy['overall_rating'] == star]
        test_star_dfs.append(sub_s.sample(min(50, len(sub_s)), random_state=42))
    test_balanced = pd.concat(test_star_dfs).sample(frac=1.0, random_state=42).reset_index(drop=True)

    # Natural Distribution Split (500 stratified random test samples)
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

    model = DiscreteHurdleAspectRecommender(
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
            h_idx, p, h_asps, hist_f, hist_mask, y_o_cont, y_o_cls, o_mask, is_disaster, y_a_cls, a_mask = [b.to(device) for b in batch]
            preds = model(h_idx, p, h_asps, hist_f, hist_mask, training=True)

            probs_5 = preds['probs_5']
            # Discrete cross-entropy on 5 stars
            log_p = torch.log(probs_5.gather(1, y_o_cls.unsqueeze(1)).squeeze(1) + 1e-8)
            loss_ce = - (log_p * o_mask).sum() / torch.clamp(o_mask.sum(), min=1.0)

            # L1 auxiliary on expected value
            loss_ev = (torch.abs(preds['pred_ev'] - y_o_cont) * o_mask).sum() / torch.clamp(o_mask.sum(), min=1.0)

            # Hurdle binary cross-entropy (cost-weighted for disasters)
            loss_hurdle = F.binary_cross_entropy_with_logits(preds['hurdle_logit'], is_disaster, pos_weight=torch.tensor(3.5, device=device))

            # Auxiliary Aspect cross-entropy (0.2871 bridge)
            B = preds['aspect_logits'].shape[0]
            asp_flat = preds['aspect_logits'].view(B * 7, 5)
            cls_flat = y_a_cls.view(B * 7)
            mask_flat = a_mask.view(B * 7).bool()
            loss_asp = F.cross_entropy(asp_flat[mask_flat], cls_flat[mask_flat]) if mask_flat.sum() > 0 else torch.tensor(0.0, device=device)

            total_loss = loss_ce + 0.5 * loss_ev + 0.5 * loss_hurdle + 0.3 * loss_asp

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
            h_idx, p, h_asps, hist_f, hist_mask, y_o_cont, y_o_cls, o_mask, is_disaster, _, _ = [b.to(device) for b in batch]
            preds = model(h_idx, p, h_asps, hist_f, hist_mask, training=False)
            pred_med = preds['pred_med'].cpu().numpy()
            pred_ev = preds['pred_ev'].cpu().numpy()
            true_o = y_o_cont.cpu().numpy()

            test_balanced['pred_med'] = pred_med
            test_balanced['pred_ev'] = pred_ev
            test_balanced['err_med'] = np.abs(pred_med - true_o)
            test_balanced['err_ev'] = np.abs(pred_ev - true_o)

            def get_bucket(c):
                if c == 0: return '0'
                elif c == 1: return '1'
                elif c <= 4: return '2-4'
                else: return '5+'
            test_balanced['bucket'] = test_balanced['train_count'].apply(get_bucket)

            print("\n" + "=" * 85)
            print("  EVALUATION 1: BALANCED STAR TEST SET (50 per star, N=250)")
            print("=" * 85)
            print(f"{'Star':<6} | {'Count':<6} | {'Mean Pred':<10} | {'Med MAE':<10} | {'EV MAE':<10} | {'Acc (±0.5)':<12} | {'Acc (±1.0)':<12}")
            print("-" * 85)
            for star in [1, 2, 3, 4, 5]:
                sub = test_balanced[test_balanced['overall_rating'] == star]
                m_p = float(sub['pred_med'].mean())
                med_mae = float(sub['err_med'].mean())
                ev_mae = float(sub['err_ev'].mean())
                acc_05 = float((sub['err_med'] <= 0.5).mean() * 100.0)
                acc_10 = float((sub['err_med'] <= 1.0).mean() * 100.0)
                print(f"{star}★     | {len(sub):<6} | {m_p:<10.2f} | {med_mae:<10.4f} | {ev_mae:<10.4f} | {acc_05:<11.1f}% | {acc_10:<11.1f}%")

            bal_overall_med = float(test_balanced['err_med'].mean())
            bal_overall_ev = float(test_balanced['err_ev'].mean())
            print("-" * 85)
            print(f"OVERALL BALANCED TEST MAE: Median = {bal_overall_med:.4f} | EV = {bal_overall_ev:.4f}")

            print("\n  User History Buckets (Balanced Test):")
            for b in ['0', '1', '2-4', '5+']:
                sub = test_balanced[test_balanced['bucket'] == b]
                b_med = float(sub['err_med'].mean()) if len(sub) > 0 else 0.0
                print(f"Bucket {b:<5} (N={len(sub):>3}): Median MAE = {b_med:.4f}")

    # 2. EVALUATION ON NATURAL EMPIRICAL TEST SET
    with torch.no_grad():
        for batch in test_nat_loader:
            h_idx, p, h_asps, hist_f, hist_mask, y_o_cont, y_o_cls, o_mask, is_disaster, _, _ = [b.to(device) for b in batch]
            preds = model(h_idx, p, h_asps, hist_f, hist_mask, training=False)
            pred_med = preds['pred_med'].cpu().numpy()
            pred_ev = preds['pred_ev'].cpu().numpy()
            true_o = y_o_cont.cpu().numpy()

            test_natural['pred_med'] = pred_med
            test_natural['err_med'] = np.abs(pred_med - true_o)
            test_natural['bucket'] = test_natural['train_count'].apply(get_bucket)

            nat_overall_mae = float(test_natural['err_med'].mean())
            nat_med_ae = float(test_natural['err_med'].median())

            print("\n" + "=" * 85)
            print(f"  EVALUATION 2: NATURAL REAL-WORLD TEST SET (N={len(test_natural)})")
            print("=" * 85)
            print(f"OVERALL NATURAL TEST MAE:    {nat_overall_mae:.4f}")
            print(f"MEDIAN ABSOLUTE ERROR (MedAE): {nat_med_ae:.4f}")
            print(f"Percentage Within ±1.0 Star:  {(test_natural['err_med'] <= 1.0).mean() * 100.0:.2f}%")
            print("-" * 85)

            print("  User History Buckets (Natural Test):")
            for b in ['0', '1', '2-4', '5+']:
                sub = test_natural[test_natural['bucket'] == b]
                b_mae = float(sub['err_med'].mean()) if len(sub) > 0 else 0.0
                print(f"Bucket {b:<5} (N={len(sub):>3}): MAE = {b_mae:.4f}")

    # 3. 10-SAMPLE AUDIT TABLE
    print("\n" + "=" * 85)
    print("  10-SAMPLE VERIFICATION AUDIT TABLE (Held-Out Temporal Test Samples)")
    print("=" * 85)
    sample_df = test_balanced.head(10)
    print(f"{'Sample #':<10} | {'Hotel ID':<10} | {'User Bucket':<12} | {'True Rating':<12} | {'Pred Rating':<12} | {'Abs Error'}")
    print("-" * 85)
    for i, row in enumerate(sample_df.itertuples()):
        print(f"Sample {i+1:<3} | {row.hotel_id:<10} | Bucket {row.bucket:<5} | {row.overall_rating:<12.1f} | {row.pred_med:<12.2f} | {row.err_med:.4f}")
    print("=" * 85)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--samples', type=int, default=5000)
    parser.add_argument('--epochs', type=int, default=10)
    args = parser.parse_args()
    run_benchmark(train_samples=args.samples, epochs=args.epochs)
