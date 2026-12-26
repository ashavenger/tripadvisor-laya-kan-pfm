"""
run_laya_integrated_recommender_test.py
=======================================
End-to-End Implementation and Comparative Benchmark of the Integrated
Laya System 1 Decision Engine + i-NHSM Collaborative Filtering + KAN Splines + PCGrad.

Architecture:
1. Laya Non-Autoregressive Decision Engine (421M ModernBERT backbone)
   - Evaluates Traveler Prior + Hotel Profile + Stay Context
   - Outputs:
     a) Calibrated Hurdle Reflex P(disaster)
     b) Calibrated 5-Star Probability Simplex P(rating)
2. i-NHSM Collaborative Filtering Neighborhood Graph (Top-10 peers)
3. Kolmogorov-Arnold Network (KAN) Univariate Gaussian Splines
4. PCGrad (Projecting Conflicting Gradients) Multi-Task Optimizer

Comparative Test:
- Baseline: Full Recommender WITHOUT Laya
- Proposed: Full Recommender WITH Laya System 1 Decision Engine
"""

import os
import sys
import json
import time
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
    ContextualPersonaGenerator,
    UnifiedINHSMRecommender
)
from benchmark_chained_backpropagation import project_conflicting_gradients


# ==============================================================================
# 1. LAYA DECISION EXTRACTION FOR INTERACTION STATES
# ==============================================================================
def extract_laya_decisions(agent, df, user_history_dict, hotel_mu_padded, hotel_to_idx, max_len=128):
    print(f"Running Laya System 1 Decision Engine on {len(df)} interaction states...")
    t0 = time.time()
    
    questions = {
        'disaster': {
            'type': 'noul',
            'instructions': 'Given the traveler expectations and experience, was this stay a complaint disaster?'
        },
        'rating': {
            'type': 'choice',
            'instructions': 'What star rating did this traveler give for this hotel stay?',
            'criteria': ['1 star', '2 stars', '3 stars', '4 stars', '5 stars']
        }
    }

    states = []
    for _, row in df.iterrows():
        uid = str(row['user_id'])
        hid = str(row['hotel_id'])
        h_idx = hotel_to_idx.get(hid, 0)
        h_mean = hotel_mu_padded[h_idx]
        price = row['price']
        city = row['location']
        text = str(row['review_text'])[:300] # concise snippet

        user_hist = user_history_dict.get(uid, [])
        if len(user_hist) > 0:
            u_avg = np.mean([r['overall'] for r in user_hist])
            u_desc = f"Repeat traveler, historical rating average {u_avg:.1f} stars ({len(user_hist)} reviews)."
        else:
            u_desc = "First-time visitor to this destination."

        h_desc = f"Hotel in {city}, historical average {h_mean:.1f} stars, price ${price:.0f}/night."

        state_dict = {
            "traveler": u_desc,
            "hotel": h_desc,
            "experience": text
        }
        states.append(state_dict)

    # Batched Laya Inference
    batch_res = agent.predict_batch(states, questions, batch_size=25, max_len=max_len, sort_by_length=True)

    laya_hurdles = []
    laya_probs = []
    star_keys = ['1 star', '2 stars', '3 stars', '4 stars', '5 stars']

    for r in batch_res:
        ans = r['answers']
        p_dis = float(ans['disaster']['noul'])
        laya_hurdles.append(p_dis)

        p_dist = ans['rating']['probabilities']
        p_5 = [float(p_dist[k]) for k in star_keys]
        laya_probs.append(p_5)

    laya_hurdles = np.array(laya_hurdles, dtype=np.float32)
    laya_probs = np.array(laya_probs, dtype=np.float32)

    print(f"Laya inference complete in {time.time() - t0:.2f}s ({ (time.time() - t0)/len(df):.3f}s/sample).")
    return laya_hurdles, laya_probs


# ==============================================================================
# 2. DATASET WITH LAYA PRIORS
# ==============================================================================
class LayaIntegratedDataset(Dataset):
    def __init__(self, df, hotel_to_idx, city_to_idx, city_median_prices,
                 price_mean, price_std, hotel_aspect_means, user_history_dict,
                 inhsm_matrix, hotel_mu, laya_hurdles, laya_probs, max_hist=5):
        
        self.hotel_indices = torch.tensor([hotel_to_idx.get(str(h), 0) for h in df['hotel_id']], dtype=torch.long)
        raw_prices = np.maximum(df['price'].values, 0)
        norm_prices = (np.log(raw_prices + 1.0) - price_mean) / (price_std + 1e-8)
        self.prices = torch.tensor(norm_prices, dtype=torch.float32).unsqueeze(-1)

        raw_overall = df['overall_rating'].values
        self.overall_continuous = torch.tensor(raw_overall, dtype=torch.float32)
        self.overall_class = torch.tensor(np.maximum(raw_overall - 1.0, 0.0).astype(np.int64), dtype=torch.long)
        self.is_disaster = torch.tensor((raw_overall <= 2.0).astype(np.float32), dtype=torch.float32)

        aspect_cols = ['value_rating', 'rooms_rating', 'location_rating', 
                       'cleanliness_rating', 'front_desk_rating', 'service_rating', 'business_rating']
        raw_aspects = df[aspect_cols].values
        self.aspect_mask = torch.tensor((raw_aspects != -1.0).astype(np.float32), dtype=torch.float32)
        self.aspect_class = torch.tensor(np.maximum(raw_aspects - 1.0, 0.0).astype(np.int64), dtype=torch.long)

        self.city_indices = torch.tensor([city_to_idx.get(loc, 0) for loc in df['location']], dtype=torch.long)
        self.hotel_aspect_priors = torch.tensor([hotel_aspect_means[hotel_to_idx.get(str(h), 0)] for h in df['hotel_id']], dtype=torch.float32)

        # Contextual Price & Temporal features
        price_feats = []
        for loc, p in zip(df['location'], raw_prices):
            med_p = city_median_prices.get(loc, 150.0)
            price_feats.append([np.log(p / max(med_p, 10.0) + 1e-4), np.log(p + 1.0)])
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

        # CF Signals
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

        # LAYA Decision Priors
        self.laya_hurdle = torch.tensor(laya_hurdles, dtype=torch.float32).unsqueeze(-1) # [N, 1]
        self.laya_probs = torch.tensor(laya_probs, dtype=torch.float32)                   # [N, 5]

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
            self.laya_hurdle[idx], self.laya_probs[idx],
            self.overall_continuous[idx], self.overall_class[idx], self.is_disaster[idx],
            self.aspect_class[idx], self.aspect_mask[idx]
        )


# ==============================================================================
# 3. LAYA-INTEGRATED RECOMMENDER MODEL
# ==============================================================================
class LayaIntegratedRecommender(UnifiedINHSMRecommender):
    """
    Extends the Unified Architecture by integrating Laya's System 1 Decision Prior:
    1. Conditioned Hurdle Gate: Fuses latent features with Laya's P(disaster).
    2. Conditioned Discrete Prior: Merges model logits with Laya's 5-star probability simplex.
    """
    def __init__(self, use_laya=True, **kwargs):
        super().__init__(**kwargs)
        self.use_laya = use_laya
        if use_laya:
            # Projection for Laya 5-star prior simplex (5-d) and hurdle (1-d)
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

    def forward_laya(self, h_idx, price, h_aspects, hist_f, hist_mask,
                     city_idx, price_feats, temp_feats, cf_sig,
                     laya_hurdle=None, laya_probs=None, training=True):
        
        # Standard Unified Forward Pass
        res = super().forward(h_idx, price, h_aspects, hist_f, hist_mask,
                              city_idx, price_feats, temp_feats, cf_sig, training=training)

        if not self.use_laya or laya_hurdle is None:
            return res

        # Inject Laya System 1 Decision Priors
        # 1. Hurdle Gate Injection
        l_gate_bias = self.laya_gate_proj(laya_hurdle)
        combined_hurdle_logit = res['hurdle_logit'] + l_gate_bias
        p_disaster = torch.sigmoid(combined_hurdle_logit)

        # 2. 5-Star Distribution Adjustment with Laya Simplex
        l_prob_bias = self.laya_prob_proj(laya_probs)
        raw_probs_5 = res['probs_5']
        # Bayesian Product of Experts: P_fused = Normalize(P_model * P_laya)
        fused_logits = torch.log(torch.clamp(raw_probs_5, min=1e-7)) + torch.log(torch.clamp(laya_probs, min=1e-7)) + l_prob_bias
        fused_probs_5 = torch.softmax(fused_logits, dim=-1)

        pred_ev = torch.sum(fused_probs_5 * self.star_values, dim=-1)
        pred_med = compute_continuous_median(fused_probs_5)

        return {
            'aspect_logits': res['aspect_logits'],
            'aspect_ev': res['aspect_ev'],
            'hurdle_logit': combined_hurdle_logit,
            'p_disaster': p_disaster,
            'probs_5': fused_probs_5,
            'pred_ev': pred_ev,
            'pred_med': pred_med
        }


# ==============================================================================
# 4. BENCHMARK EXECUTION
# ==============================================================================
def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("=" * 90)
    print("  COMPARATIVE TEST: WITHOUT LAYA vs. WITH LAYA SYSTEM 1 DECISION ENGINE")
    print("=" * 90)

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
    city_to_idx = {c: i for i, c in enumerate(cities)}
    num_cities = len(city_to_idx)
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

    # Sample focused slices: 100 Train, 50 Held-Out Test
    N_TRAIN = 100
    N_TEST = 50
    train_slice = train_df[train_df['overall_rating'] >= 1.0].sample(n=N_TRAIN, random_state=42).reset_index(drop=True)
    test_slice = test_df[test_df['overall_rating'] >= 1.0].sample(n=N_TEST, random_state=42).reset_index(drop=True)

    # 2. Extract Laya System 1 Decisional Priors
    agent = laya.load('convaiinnovations/laya', device='cpu')
    train_laya_h, train_laya_p = extract_laya_decisions(agent, train_slice, user_history_dict, hotel_mu_padded, hotel_to_idx)
    test_laya_h, test_laya_p = extract_laya_decisions(agent, test_slice, user_history_dict, hotel_mu_padded, hotel_to_idx)

    # Build Datasets
    train_ds = LayaIntegratedDataset(
        train_slice, hotel_to_idx, city_to_idx, city_median_prices,
        price_mean, price_std, hotel_aspect_means, user_history_dict,
        inhsm_matrix, hotel_mu_padded, train_laya_h, train_laya_p
    )
    test_ds = LayaIntegratedDataset(
        test_slice, hotel_to_idx, city_to_idx, city_median_prices,
        price_mean, price_std, hotel_aspect_means, user_history_dict,
        inhsm_matrix, hotel_mu_padded, test_laya_h, test_laya_p
    )

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    bce_loss = nn.BCEWithLogitsLoss()

    # Helper training loop
    def train_and_eval(use_laya=False):
        seed_everything(42)
        model = LayaIntegratedRecommender(
            use_laya=use_laya,
            num_hotels=num_hotels,
            num_cities=num_cities,
            hotel_tokens_tensor=hotel_tokens,
            inhsm_topk_indices=topk_indices_padded,
            inhsm_topk_weights=topk_weights_padded,
            hidden_dim=64,
            subspace_dim=16
        ).to(device)

        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

        for ep in range(1, 9):
            model.train()
            for batch in train_loader:
                (h_idx, price, h_asp, hist_f, hist_m, c_idx, p_feat, t_feat, cf_sig,
                 l_h, l_p, y_cont, y_cls, y_disaster, asp_cls, asp_mask) = [b.to(device) for b in batch]

                opt.zero_grad()
                out = model.forward_laya(
                    h_idx, price, h_asp, hist_f, hist_m, c_idx, p_feat, t_feat, cf_sig,
                    l_h if use_laya else None, l_p if use_laya else None, training=True
                )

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

        # Eval
        model.eval()
        preds_med = []
        trues = []
        with torch.no_grad():
            for batch in test_loader:
                (h_idx, price, h_asp, hist_f, hist_m, c_idx, p_feat, t_feat, cf_sig,
                 l_h, l_p, y_cont, y_cls, y_disaster, asp_cls, asp_mask) = [b.to(device) for b in batch]
                out = model.forward_laya(
                    h_idx, price, h_asp, hist_f, hist_m, c_idx, p_feat, t_feat, cf_sig,
                    l_h if use_laya else None, l_p if use_laya else None, training=False
                )
                preds_med.extend(out['pred_med'].cpu().numpy())
                trues.extend(y_cont.cpu().numpy())

        preds_med = np.array(preds_med)
        trues = np.array(trues)
        mae = float(np.mean(np.abs(preds_med - trues)))
        nmae = float(mae / 4.0)
        medae = float(np.median(np.abs(preds_med - trues)))
        rmse = float(np.sqrt(np.mean((preds_med - trues) ** 2)))
        w1 = float(np.mean(np.abs(preds_med - trues) <= 1.0) * 100)

        return mae, nmae, medae, rmse, w1, preds_med, trues

    print("\nTraining Baseline Model (WITHOUT Laya)...")
    mae_base, nmae_base, medae_base, rmse_base, w1_base, preds_base, trues_base = train_and_eval(use_laya=False)

    print("Training Integrated Model (WITH Laya System 1 Decision Engine)...")
    mae_laya, nmae_laya, medae_laya, rmse_laya, w1_laya, preds_laya, trues_laya = train_and_eval(use_laya=True)

    # Output Side-by-Side Comparison
    print("\n" + "=" * 90)
    print("  HEAD-TO-HEAD BENCHMARK: WITHOUT LAYA vs. WITH LAYA SYSTEM 1")
    print("=" * 90)
    print(f"{'Metric':<25}{'WITHOUT Laya':<20}{'WITH Laya':<20}{'Impact':<15}")
    print("-" * 80)
    print(f"{'Normalized MAE (NMAE)':<25}{nmae_base:<20.4f}{nmae_laya:<20.4f}{nmae_laya - nmae_base:<+15.4f}")
    print(f"{'Natural MAE (stars)':<25}{mae_base:<20.4f}{mae_laya:<20.4f}{mae_laya - mae_base:<+15.4f}")
    print(f"{'Natural MedAE (stars)':<25}{medae_base:<20.4f}{medae_laya:<20.4f}{medae_laya - medae_base:<+15.4f}")
    print(f"{'Natural RMSE':<25}{rmse_base:<20.4f}{rmse_laya:<20.4f}{rmse_laya - rmse_base:<+15.4f}")
    print(f"{'Within ±1★ Accuracy':<25}{w1_base:<19.1f}%{w1_laya:<19.1f}%{w1_laya - w1_base:<+14.1f}%")
    print("=" * 90)

    # 10-Sample Head-to-Head Audit Table
    print("\nHead-to-Head 10-Sample Inspection Audit Table:")
    print(f"{'Idx':<4}{'True':<8}{'Without Laya':<16}{'WITH LAYA':<16}{'Err (Base)':<14}{'Err (Laya)':<14}")
    print("-" * 72)
    for i in range(10):
        t_v = trues_base[i]
        p_b = preds_base[i]
        p_l = preds_laya[i]
        e_b = abs(t_v - p_b)
        e_l = abs(t_v - p_l)
        print(f"{i+1:<4}{t_v:<8.1f}{p_b:<16.2f}{p_l:<16.2f}{e_b:<14.2f}{e_l:<14.2f}")
    print("=" * 90)

if __name__ == "__main__":
    main()
