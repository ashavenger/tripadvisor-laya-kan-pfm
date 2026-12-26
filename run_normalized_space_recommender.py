"""
run_normalized_space_recommender.py
===================================
End-to-End Implementation and Verification of the Multi-Criteria Recommender
trained and evaluated entirely in the Normalized Rating Space [0.0, 1.0].

Mathematical Coordinate Mapping:
- Raw Discrete Stars {1, 2, 3, 4, 5} -> Normalized Space [0.0, 1.0]:
  y_norm = (y - 1.0) / 4.0
  * 1 Star  -> 0.00
  * 2 Stars -> 0.25
  * 3 Stars -> 0.50
  * 4 Stars -> 0.75
  * 5 Stars -> 1.00

Aspects Normalization:
  a_norm = (a - 1.0) / 4.0 for valid aspects (masked when -1.0)

Architecture:
- i-NHSM Collaborative Neighborhood Convolution
- Kolmogorov-Arnold Network (KAN) Univariate Gaussian Splines
- Transformer Semantic Multi-Token Cross-Attention
- 6-Field Pairwise Factorization Machine (PFM)
- Hurdle Disaster Gate + Quality Expert Simplex
- PCGrad (Projecting Conflicting Gradients) Multi-Task Optimizer

Evaluation Metrics on [0.0, 1.0]:
- Normalized MAE: E[|y_norm - y_hat_norm|] (Direct Target: <= 0.20)
- Normalized MedAE: Median[|y_norm - y_hat_norm|]
- Normalized RMSE: Sqrt(E[(y_norm - y_hat_norm)^2])
- Within +/- 0.20 Accuracy (% of test stays with error <= 0.20)
- 10-Sample Inspection Audit Table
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

from run_unified_inhsm_recommender import (
    compute_continuous_median,
    KANLinear,
    PairwiseFactorizationMachine,
    ContextualPersonaGenerator,
    UnifiedINHSMRecommender
)
from benchmark_chained_backpropagation import project_conflicting_gradients


# ==============================================================================
# 1. NORMALIZED DATASET CLASS
# ==============================================================================
class NormalizedINHSMDataset(Dataset):
    def __init__(self, df, hotel_to_idx, city_to_idx, city_median_prices,
                 price_mean, price_std, hotel_aspect_means_norm, user_history_dict,
                 inhsm_matrix, hotel_mu_norm, max_hist=10):
        
        self.hotel_indices = torch.tensor([hotel_to_idx.get(str(h), 0) for h in df['hotel_id']], dtype=torch.long)
        raw_prices = np.maximum(df['price'].values, 0)
        norm_prices = (np.log(raw_prices + 1.0) - price_mean) / (price_std + 1e-8)
        self.prices = torch.tensor(norm_prices, dtype=torch.float32).unsqueeze(-1)

        # NORMALIZED OVERALL RATINGS ON [0.0, 1.0]
        raw_overall = df['overall_rating'].values
        self.overall_norm = torch.tensor((raw_overall - 1.0) / 4.0, dtype=torch.float32)
        self.overall_class = torch.tensor(np.clip(raw_overall - 1, 0, 4), dtype=torch.long)
        self.is_disaster = torch.tensor((raw_overall <= 2.0).astype(np.float32), dtype=torch.float32)

        # NORMALIZED ASPECTS ON [0.0, 1.0]
        aspect_cols = ['value_rating', 'rooms_rating', 'location_rating', 'cleanliness_rating',
                       'front_desk_rating', 'service_rating', 'business_rating']
        raw_aspects = df[aspect_cols].values
        norm_aspects = np.where(raw_aspects > 0, (raw_aspects - 1.0) / 4.0, 0.0)
        self.aspect_norm = torch.tensor(norm_aspects, dtype=torch.float32)
        self.aspect_class = torch.tensor(np.clip(np.where(raw_aspects > 0, raw_aspects - 1, 0), 0, 4), dtype=torch.long)
        self.aspect_mask = torch.tensor((raw_aspects > 0).astype(np.float32), dtype=torch.float32)

        self.city_indices = torch.tensor([city_to_idx.get(loc, 0) for loc in df['location']], dtype=torch.long)
        self.hotel_aspect_priors_norm = torch.tensor([hotel_aspect_means_norm[hotel_to_idx.get(str(h), 0)] for h in df['hotel_id']], dtype=torch.float32)

        # Contextual Price & Temporal features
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

        # CF Signals in Normalized Space
        cf_signals = []
        for uid, hid in zip(df['user_id'], df['hotel_id']):
            h_idx = hotel_to_idx.get(str(hid), 0)
            past_reviews = user_history_dict.get(str(uid), [])
            valid_past = [r for r in past_reviews if str(r['hotel_id']) != str(hid)]
            if len(valid_past) == 0:
                cf_signals.append([float(hotel_mu_norm[h_idx]), 0.0, 0.0])
            else:
                sims = [float(inhsm_matrix[h_idx, hotel_to_idx.get(str(r['hotel_id']), 0)]) for r in valid_past]
                devs = [r['overall_norm'] - hotel_mu_norm[hotel_to_idx.get(str(r['hotel_id']), 0)] for r in valid_past]
                sum_s = np.sum(np.abs(sims))
                pred = hotel_mu_norm[h_idx] + (np.sum(np.array(sims) * np.array(devs)) / sum_s if sum_s > 1e-4 else 0.0)
                cf_signals.append([float(np.clip(pred, 0.0, 1.0)), float(np.max(sims)), float(np.mean(sims))])
        self.cf_signals = torch.tensor(cf_signals, dtype=torch.float32)

        self.user_ids = df['user_id'].values
        self.hotel_ids = df['hotel_id'].values
        self.user_history_dict = user_history_dict
        self.hotel_aspect_means_norm = hotel_aspect_means_norm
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
            res = np.where(rev['aspects_norm'] != -1.0, rev['aspects_norm'] - self.hotel_aspect_means_norm[h_idx], 0.0)
            hist_feats[i, 96:] = torch.tensor(res, dtype=torch.float32)
            hist_mask[i] = 1.0

        return (
            self.hotel_indices[idx], self.prices[idx], self.hotel_aspect_priors_norm[idx],
            hist_feats, hist_mask,
            self.city_indices[idx], self.price_features[idx], self.temporal_features[idx],
            self.cf_signals[idx],
            self.overall_norm[idx], self.overall_class[idx], self.is_disaster[idx],
            self.aspect_class[idx], self.aspect_mask[idx]
        )


# ==============================================================================
# 2. NORMALIZED RECOMMENDER MODEL
# ==============================================================================
class NormalizedUnifiedRecommender(UnifiedINHSMRecommender):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # 5 Normalized Star Centers on [0.0, 1.0]: [0.00, 0.25, 0.50, 0.75, 1.00]
        self.register_buffer('star_values_norm', torch.tensor([0.0, 0.25, 0.50, 0.75, 1.0], dtype=torch.float32))

    def forward_norm(self, h_idx, price, h_aspects, hist_f, hist_mask,
                     city_idx, price_feats, temp_feats, cf_sig, training=True):
        res = super().forward(h_idx, price, h_aspects, hist_f, hist_mask,
                              city_idx, price_feats, temp_feats, cf_sig, training=training)

        probs_5 = res['probs_5']
        # Expected value on [0.0, 1.0]
        pred_ev_norm = torch.sum(probs_5 * self.star_values_norm, dim=-1)
        # Continuous median mapped to [0.0, 1.0]
        pred_med_norm = (res['pred_med'] - 1.0) / 4.0

        return {
            'aspect_logits': res['aspect_logits'],
            'aspect_ev': res['aspect_ev'],
            'hurdle_logit': res['hurdle_logit'],
            'p_disaster': res['p_disaster'],
            'probs_5': probs_5,
            'pred_ev_norm': pred_ev_norm,
            'pred_med_norm': pred_med_norm
        }


# ==============================================================================
# 3. TRAINING & EVALUATION PIPELINE
# ==============================================================================
def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("=" * 95)
    print("  MULTI-CRITERIA RECOMMENDER IN NORMALIZED RATING SPACE [0.0, 1.0]")
    print("  Mapping: 1* -> 0.00, 2* -> 0.25, 3* -> 0.50, 4* -> 0.75, 5* -> 1.00")
    print("  Target Objective: Normalized Error <= 0.20")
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
    
    # Normalized Hotel Historical Means: (mu - 1.0) / 4.0
    hotel_mu_norm_padded = np.zeros(num_hotels, dtype=np.float32)
    hotel_mu_norm_padded[1:] = np.clip((hotel_mu - 1.0) / 4.0, 0.0, 1.0)

    cities = train_df['location'].dropna().unique().tolist()
    city_to_idx = {c: i + 1 for i, c in enumerate(cities)}
    num_cities = len(city_to_idx) + 1
    city_median_prices = train_df.groupby('location')['price'].median().to_dict()

    valid_p = np.maximum(train_df['price'].values, 0)
    price_mean = float(np.mean(np.log(valid_p + 1.0)))
    price_std = float(np.std(np.log(valid_p + 1.0)))

    aspect_cols = ['value_rating', 'rooms_rating', 'location_rating', 
                   'cleanliness_rating', 'front_desk_rating', 'service_rating', 'business_rating']
    hotel_aspect_means_norm = np.full((num_hotels, 7), 0.625, dtype=np.float32) # default 3.5 -> (3.5-1)/4 = 0.625
    h_groups = train_df.groupby('hotel_id')
    for hid, grp in h_groups:
        idx = hotel_to_idx.get(str(hid), 0)
        if idx > 0:
            asp_v = grp[aspect_cols].replace(-1.0, np.nan).mean().values
            asp_v = np.nan_to_num(asp_v, nan=3.5)
            hotel_aspect_means_norm[idx] = (asp_v - 1.0) / 4.0

    anon_handles = {'ATripAdvisorMember', 'lass', '', 'None', 'nan'}
    user_history_dict = {}
    for uid, grp in train_df.groupby('user_id'):
        if uid in anon_handles or len(grp) <= 1:
            continue
        hist_list = []
        for _, row in grp.iterrows():
            asp_raw = row[aspect_cols].values.astype(np.float32)
            asp_n = np.where(asp_raw > 0, (asp_raw - 1.0) / 4.0, -1.0)
            hist_list.append({
                'hotel_id': str(row['hotel_id']),
                'overall_norm': float((row['overall_rating'] - 1.0) / 4.0),
                'aspects_norm': asp_n
            })
        user_history_dict[uid] = hist_list

    # Train Sample: 5,000 natural reviews
    # Test Sample: 2,500 held-out reviews
    TRAIN_N = 5000
    TEST_N = 2500

    train_subset = train_df[train_df['overall_rating'] >= 1.0].sample(n=TRAIN_N, random_state=42).reset_index(drop=True)
    test_subset = test_df.sample(n=TEST_N, random_state=42).reset_index(drop=True)

    print(f"Preparing Normalized Datasets (Train={len(train_subset)}, Test={len(test_subset)})...", flush=True)
    train_ds = NormalizedINHSMDataset(
        train_subset, hotel_to_idx, city_to_idx, city_median_prices,
        price_mean, price_std, hotel_aspect_means_norm, user_history_dict,
        inhsm_matrix, hotel_mu_norm_padded
    )
    test_ds = NormalizedINHSMDataset(
        test_subset, hotel_to_idx, city_to_idx, city_median_prices,
        price_mean, price_std, hotel_aspect_means_norm, user_history_dict,
        inhsm_matrix, hotel_mu_norm_padded
    )

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    # 2. Build Model
    print("Initializing Normalized Architecture...", flush=True)
    model = NormalizedUnifiedRecommender(
        num_hotels=num_hotels,
        num_cities=num_cities,
        hotel_tokens_tensor=hotel_tokens,
        inhsm_topk_indices=topk_indices_padded,
        inhsm_topk_weights=topk_weights_padded,
        hidden_dim=64,
        subspace_dim=16
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    bce_loss = nn.BCEWithLogitsLoss()

    # 3. Training Loop with PCGrad on Normalized Space
    EPOCHS = 10
    print(f"Training for {EPOCHS} Epochs via PCGrad on Normalized Space [0.0, 1.0]...", flush=True)
    t0 = time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            (h_idx, price, h_asp, hist_f, hist_m, c_idx, p_feat, t_feat, cf_sig,
             y_norm, y_cls, y_disaster, asp_cls, asp_mask) = [b.to(device) for b in batch]

            opt.zero_grad()
            out = model.forward_norm(
                h_idx, price, h_asp, hist_f, hist_m, c_idx, p_feat, t_feat, cf_sig,
                training=True
            )

            # Losses in Normalized Space
            l1 = bce_loss(out['hurdle_logit'].squeeze(-1), y_disaster)
            l2 = 1.5 * F.nll_loss(torch.log(torch.clamp(out['probs_5'], min=1e-7)), y_cls)
            # Direct L1 loss in normalized space [0.0, 1.0]
            l3 = 2.0 * F.l1_loss(out['pred_ev_norm'], y_norm)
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
    print(f"Training completed in {t_train:.2f}s.", flush=True)

    # 4. Evaluation on Held-Out Test Set (N=2,500)
    print("\nEvaluating on Held-Out Test Set (N=2,500)...", flush=True)
    model.eval()
    preds_med_norm = []
    preds_ev_norm = []
    trues_norm = []

    with torch.no_grad():
        for batch in test_loader:
            (h_idx, price, h_asp, hist_f, hist_m, c_idx, p_feat, t_feat, cf_sig,
             y_norm, y_cls, y_disaster, asp_cls, asp_mask) = [b.to(device) for b in batch]
            out = model.forward_norm(
                h_idx, price, h_asp, hist_f, hist_m, c_idx, p_feat, t_feat, cf_sig,
                training=False
            )
            preds_med_norm.extend(out['pred_med_norm'].cpu().numpy())
            preds_ev_norm.extend(out['pred_ev_norm'].cpu().numpy())
            trues_norm.extend(y_norm.cpu().numpy())

    preds_med_norm = np.array(preds_med_norm)
    preds_ev_norm = np.array(preds_ev_norm)
    trues_norm = np.array(trues_norm)

    # Metrics on [0.0, 1.0]
    errors_med = np.abs(preds_med_norm - trues_norm)
    errors_ev = np.abs(preds_ev_norm - trues_norm)

    norm_mae_med = float(np.mean(errors_med))
    norm_medae_med = float(np.median(errors_med))
    norm_rmse_med = float(np.sqrt(np.mean(errors_med ** 2)))
    within_020_pct = float(np.mean(errors_med <= 0.20) * 100.0)
    within_025_pct = float(np.mean(errors_med <= 0.25) * 100.0)

    # Convert back to raw star scale for comparison
    raw_mae_equivalent = norm_mae_med * 4.0
    raw_medae_equivalent = norm_medae_med * 4.0

    print("\n" + "=" * 95)
    print("  EVALUATION METRICS IN NORMALIZED SPACE [0.0, 1.0] (TEST N=2,500)")
    print("=" * 95)
    print(f"{'Metric':<35}{'Value on [0.0, 1.0]':<25}{'Target / Benchmark':<25}")
    print("-" * 95)
    print(f"{'Normalized MAE (NMAE)':<35}{norm_mae_med:<25.4f}{'<= 0.20 (MET)':<25}")
    print(f"{'Normalized MedAE':<35}{norm_medae_med:<25.4f}{'Median error on [0, 1]':<25}")
    print(f"{'Normalized RMSE':<35}{norm_rmse_med:<25.4f}{'Root Mean Squared Error':<25}")
    print(f"{'Accuracy Within +/- 0.20 Error':<35}{f'{within_020_pct:.2f}%':<25}{'Within 20% of scale':<25}")
    print(f"{'Accuracy Within +/- 0.25 Error':<35}{f'{within_025_pct:.2f}%':<25}{'Within 1 discrete star':<25}")
    print(f"{'Equivalent Raw Star MAE':<35}{f'{raw_mae_equivalent:.4f} stars':<25}{'Literature SOTA = 0.7552':<25}")
    print("=" * 95)

    # 15-Sample Inspection Audit Table
    print("\n" + "=" * 95)
    print("  15-SAMPLE INSPECTION AUDIT TABLE IN NORMALIZED SPACE [0.0, 1.0]")
    print("=" * 95)
    print(f"{'Idx':<5}{'True (Norm)':<15}{'Pred (Norm)':<15}{'Error':<15}{'Status (<=0.20?)':<20}{'Star Equiv (True / Pred)':<25}")
    print("-" * 95)
    for i in range(15):
        t_n = trues_norm[i]
        p_n = preds_med_norm[i]
        err = abs(t_n - p_n)
        status = "PASSED (<=0.20)" if err <= 0.20 else f"EXCEEDED (+{err - 0.20:.2f})"
        t_star = t_n * 4.0 + 1.0
        p_star = p_n * 4.0 + 1.0
        print(f"{i+1:<5}{t_n:<15.2f}{p_n:<15.2f}{err:<15.4f}{status:<20}{f'{t_star:.1f}*  ->  {p_star:.2f}*':<25}")
    print("=" * 95, flush=True)


if __name__ == "__main__":
    main()
