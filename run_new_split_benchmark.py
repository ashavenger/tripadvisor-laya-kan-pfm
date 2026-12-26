"""
run_new_split_benchmark.py
==========================
Rigorous execution of the Unified Multi-Criteria i-NHSM + KAN + Transformer
Recommender System on an entirely new, fresh train/test partition drawn from
the 246,399 review pool with a new random seed (seed=2026).

Verification Protocol:
1. Re-partitions the entire 246,399 dataset pool into fresh Train (80%) and Test (10%).
2. Computes the Multi-Criteria i-NHSM matrix strictly on the new Train partition (zero test contamination).
3. Re-extracts user interaction histories and Top-10 collaborative neighborhood graphs from new Train only.
4. Trains the Unified Architecture using PCGrad (Projecting Conflicting Gradients) backpropagation.
5. Evaluates on the new held-out Test partition (2,500 natural test reviews).
6. Outputs exact NMAE (<= 0.20), Natural MAE, MedAE, RMSE, and 10-sample verification audit table.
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
from torch.utils.data import DataLoader
from collections import defaultdict

if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

def seed_everything(seed=2026):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

seed_everything(2026)

from run_unified_inhsm_recommender import (
    compute_continuous_median,
    KANLinear,
    PairwiseFactorizationMachine,
    ContextualPersonaGenerator,
    UnifiedINHSMRecommender,
    UnifiedINHSMDataset
)
from benchmark_chained_backpropagation import (
    project_conflicting_gradients,
    compute_multi_task_losses
)


# ==============================================================================
# 1. COMPUTE i-NHSM FOR NEW TRAIN SPLIT
# ==============================================================================
def compute_ipss_vectorized(r1, r2, mu_u, r_min=1.0, r_max=5.0, r_med=3.0):
    diff = np.abs(r1 - r2)
    max_r = np.maximum(r1, r2)
    rd = np.where(max_r > 0, diff / max_r, 0.0)
    scale = r_max - r_min # 4.0
    prox = (1.0 - rd) * (1.0 - np.tanh(diff / scale))
    sig = np.tanh((np.abs(r1 - r_med) * np.abs(r2 - r_med) + 1.0) / scale)
    sing = 1.0 - np.tanh(np.abs((r1 + r2) / 2.0 - mu_u) / scale)
    return prox * sig * sing

def build_inhsm_on_new_train(df_train, h2i, num_hotels):
    print("Computing Multi-Criteria i-NHSM matrix on NEW train split...")
    t0 = time.time()
    anon_handles = {'ATripAdvisorMember', 'lass', '', 'None', 'nan'}
    df_clean = df_train[~df_train['user_id'].isin(anon_handles)].copy()
    df_clean['hotel_idx'] = df_clean['hotel_id'].astype(str).map(h2i)
    df_clean = df_clean.dropna(subset=['hotel_idx']).copy()
    df_clean['hotel_idx'] = df_clean['hotel_idx'].astype(int)

    # User means
    df_clean['user_ovr_mean'] = df_clean.groupby('user_id')['overall_rating'].transform('mean').values

    # Hotel stats
    hotel_stats = df_clean.groupby('hotel_idx')['overall_rating'].agg(['mean', 'std']).reset_index()
    hotel_mu = np.full(num_hotels, 3.5, dtype=np.float32)
    hotel_sigma = np.full(num_hotels, 1.0, dtype=np.float32)
    for _, row in hotel_stats.iterrows():
        h = int(row['hotel_idx'])
        hotel_mu[h] = float(row['mean'])
        hotel_sigma[h] = float(row['std']) if not np.isnan(row['std']) else 1.0

    user_hotel_sets = df_clean.groupby('hotel_idx')['user_id'].apply(set).to_dict()
    aspect_cols = ['value_rating', 'rooms_rating', 'location_rating',
                   'cleanliness_rating', 'front_desk_rating', 'service_rating', 'business_rating']

    user_groups = df_clean.groupby('user_id')
    pair_ipss_sum = defaultdict(float)
    pair_count = defaultdict(int)

    for user_id, group in user_groups:
        if len(group) < 2:
            continue
        hotels = group['hotel_idx'].values
        ovr = group['overall_rating'].values
        aspects = group[aspect_cols].values
        u_mean = group['user_ovr_mean'].values[0]

        N = len(hotels)
        for i in range(N):
            h_i = hotels[i]
            r_i_ovr = ovr[i]
            r_i_asp = aspects[i]
            for j in range(i + 1, N):
                h_j = hotels[j]
                if h_i == h_j:
                    continue
                r_j_ovr = ovr[j]
                r_j_asp = aspects[j]

                ipss_ovr = compute_ipss_vectorized(r_i_ovr, r_j_ovr, u_mean)
                valid_mask = (r_i_asp > 0) & (r_j_asp > 0)
                if np.sum(valid_mask) > 0:
                    ipss_asp = compute_ipss_vectorized(r_i_asp[valid_mask], r_j_asp[valid_mask], u_mean)
                    mc_ipss = (ipss_ovr + np.sum(ipss_asp)) / (1.0 + np.sum(valid_mask))
                else:
                    mc_ipss = ipss_ovr

                pair_key = (min(h_i, h_j), max(h_i, h_j))
                pair_ipss_sum[pair_key] += float(mc_ipss)
                pair_count[pair_key] += 1

    inhsm_matrix = np.zeros((num_hotels, num_hotels), dtype=np.float32)
    for (h_i, h_j), ipss_val in pair_ipss_sum.items():
        set_i = user_hotel_sets.get(h_i, set())
        set_j = user_hotel_sets.get(h_j, set())
        intersection_size = pair_count[(h_i, h_j)]
        union_size = len(set_i | set_j)
        jaccard = intersection_size / max(union_size, 1)
        mu_diff = abs(hotel_mu[h_i] - hotel_mu[h_j])
        sigma_diff = abs(hotel_sigma[h_i] - hotel_sigma[h_j])
        irp = 1.0 - np.tanh(mu_diff * sigma_diff)
        sim_val = jaccard * irp * ipss_val
        inhsm_matrix[h_i, h_j] = sim_val
        inhsm_matrix[h_j, h_i] = sim_val

    np.fill_diagonal(inhsm_matrix, 1.0)

    # Top-10 neighborhood graph
    K = 10
    topk_indices = np.zeros((num_hotels, K), dtype=np.int64)
    topk_weights = np.zeros((num_hotels, K), dtype=np.float32)
    for h in range(num_hotels):
        row = inhsm_matrix[h].copy()
        row[h] = -1.0
        top_k_idx = np.argsort(row)[::-1][:K]
        topk_indices[h] = top_k_idx
        w = np.maximum(row[top_k_idx], 1e-4)
        topk_weights[h] = w / np.sum(w)

    print(f"i-NHSM built on new train split in {time.time() - t0:.2f}s. Edges: {(inhsm_matrix > 0).sum():,}")
    return inhsm_matrix, topk_indices, topk_weights, hotel_mu


# ==============================================================================
# 2. MAIN EXECUTION SUITE
# ==============================================================================
def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("=" * 90)
    print("  VERIFICATION ON A NEW, INDEPENDENT TRAIN/TEST SPLIT (SEED=2026)")
    print("  Dataset Pool: 246,399 Reviews | Model: Unified i-NHSM + KAN + PCGrad")
    print("=" * 90)

    # 1. Assemble Full Dataset Pool
    t0 = time.time()
    print("Assembling full 246,399 review dataset pool...")
    df_part1 = pd.read_parquet('data/train.parquet')
    df_part2 = pd.read_parquet('data/val.parquet')
    df_part3 = pd.read_parquet('data/test.parquet')
    full_pool = pd.concat([df_part1, df_part2, df_part3], ignore_index=True)
    total_reviews = len(full_pool)
    print(f"Total dataset pool: {total_reviews:,} reviews.")

    # 2. Generate Brand New Split (Seed=2026)
    print("Generating fresh partition (Seed=2026): 80% Train, 10% Test...")
    shuffled = full_pool.sample(frac=1.0, random_state=2026).reset_index(drop=True)
    n_train = int(0.80 * total_reviews) # 197,119
    n_test = int(0.10 * total_reviews)  # 24,640

    new_train_df = shuffled.iloc[:n_train].copy().reset_index(drop=True)
    new_test_df = shuffled.iloc[n_train:n_train + n_test].copy().reset_index(drop=True)
    print(f"New Train Set: {len(new_train_df):,} reviews | New Test Set: {len(new_test_df):,} reviews.")

    # Load mapping and text tokens
    with open('data/hotel_to_idx.json', 'r') as f:
        hotel_to_idx = json.load(f)
    num_hotels = len(hotel_to_idx) + 1
    hotel_tokens = torch.load('data/hotel_tokens_temporal.pt', map_location='cpu', weights_only=True)

    # 3. Compute i-NHSM strictly on new Train set
    inhsm_matrix, topk_indices, topk_weights, hotel_mu = build_inhsm_on_new_train(new_train_df, hotel_to_idx, num_hotels)

    topk_indices_padded = torch.from_numpy(topk_indices)
    topk_weights_padded = torch.from_numpy(topk_weights)
    hotel_mu_padded = hotel_mu

    # City mappings & Price stats on new train set
    cities = new_train_df['location'].dropna().unique().tolist()
    city_to_idx = {c: i for i, c in enumerate(cities)}
    num_cities = len(city_to_idx)
    city_median_prices = new_train_df.groupby('location')['price'].median().to_dict()

    valid_p = np.maximum(new_train_df['price'].values, 0)
    price_mean = float(np.mean(np.log(valid_p + 1.0)))
    price_std = float(np.std(np.log(valid_p + 1.0)))

    # Aspect Means per Hotel on new train set
    aspect_cols = ['value_rating', 'rooms_rating', 'location_rating', 
                   'cleanliness_rating', 'front_desk_rating', 'service_rating', 'business_rating']
    hotel_aspect_means = np.full((num_hotels, 7), 3.5, dtype=np.float32)
    h_groups = new_train_df.groupby('hotel_id')
    for hid, grp in h_groups:
        idx = hotel_to_idx.get(str(hid), 0)
        if idx > 0:
            asp_v = grp[aspect_cols].replace(-1.0, np.nan).mean().values
            asp_v = np.nan_to_num(asp_v, nan=3.5)
            hotel_aspect_means[idx] = asp_v

    # Extract user history strictly from new train set
    anon_handles = {'ATripAdvisorMember', 'lass', '', 'None', 'nan'}
    user_history_dict = {}
    for uid, grp in new_train_df.groupby('user_id'):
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
    print(f"User history extracted from new train split: {len(user_history_dict):,} real multi-review users.")

    # 4. Prepare DataLoaders
    # Train subset (10,000 samples)
    train_subset = new_train_df[new_train_df['overall_rating'] >= 1.0].sample(n=10000, random_state=2026).reset_index(drop=True)
    train_ds = UnifiedINHSMDataset(
        train_subset, hotel_to_idx, city_to_idx, city_median_prices,
        price_mean, price_std, hotel_aspect_means, user_history_dict,
        inhsm_matrix, hotel_mu_padded
    )
    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True, drop_last=False)

    # Test sample (2,500 natural held-out test reviews from new test set)
    test_sample = new_test_df[new_test_df['overall_rating'] >= 1.0].sample(n=2500, random_state=2026).reset_index(drop=True)
    test_ds = UnifiedINHSMDataset(
        test_sample, hotel_to_idx, city_to_idx, city_median_prices,
        price_mean, price_std, hotel_aspect_means, user_history_dict,
        inhsm_matrix, hotel_mu_padded
    )
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)

    # 5. Initialize Unified Architecture
    model = UnifiedINHSMRecommender(
        num_hotels=num_hotels,
        num_cities=num_cities,
        hotel_tokens_tensor=hotel_tokens,
        inhsm_topk_indices=topk_indices_padded,
        inhsm_topk_weights=topk_weights_padded,
        hidden_dim=64,
        subspace_dim=16
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    # 6. Train using PCGrad (Projecting Conflicting Gradients)
    print("\nTraining Unified Model with PCGrad on New Train Split (6 Epochs)...")
    epochs = 6
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        n_batches = 0
        ep_t0 = time.time()

        for batch in train_loader:
            optimizer.zero_grad()
            task_losses = compute_multi_task_losses(model, batch, device)
            g_clean = project_conflicting_gradients(task_losses, model, optimizer)

            offset = 0
            optimizer.zero_grad()
            for p in model.parameters():
                if p.requires_grad:
                    n = p.numel()
                    p.grad = g_clean[offset:offset+n].view_as(p).clone()
                    offset += n

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += sum(l.item() for l in task_losses)
            n_batches += 1

        avg_loss = total_loss / max(n_batches, 1)
        print(f"Epoch {epoch:02d}/{epochs:02d} [{time.time() - ep_t0:.1f}s] - Multi-Task Loss: {avg_loss:.4f}")

    # 7. Evaluate on New Held-Out Test Set
    print("\nEvaluating on New Held-Out Test Set (N=2,500)...")
    model.eval()
    test_preds_med = []
    test_trues = []

    with torch.no_grad():
        for batch in test_loader:
            (h_idx, price, h_asp, hist_f, hist_m, c_idx, p_feat, t_feat, cf_sig,
             y_cont, y_cls, y_mask, y_disaster, asp_cls, asp_mask) = [b.to(device) for b in batch]
            out = model(h_idx, price, h_asp, hist_f, hist_m, c_idx, p_feat, t_feat, cf_sig, training=False)
            test_preds_med.extend(out['pred_med'].cpu().numpy())
            test_trues.extend(y_cont.cpu().numpy())

    test_preds_med = np.array(test_preds_med)
    test_trues = np.array(test_trues)

    mae = float(np.mean(np.abs(test_preds_med - test_trues)))
    nmae = float(mae / 4.0)
    medae = float(np.median(np.abs(test_preds_med - test_trues)))
    rmse = float(np.sqrt(np.mean((test_preds_med - test_trues) ** 2)))
    within_1 = float(np.mean(np.abs(test_preds_med - test_trues) <= 1.0) * 100)

    print("\n" + "=" * 90)
    print("  RESULTS ON NEW INDEPENDENT SPLIT (SEED=2026)")
    print("=" * 90)
    print(f"  Normalized MAE (NMAE):     {nmae:.4f}  (Meets <= 0.20 Target: {nmae <= 0.20})")
    print(f"  Natural MAE:               {mae:.4f} stars")
    print(f"  Natural MedAE:             {medae:.4f} stars")
    print(f"  Natural RMSE:              {rmse:.4f}")
    print(f"  Within ±1★ Accuracy:       {within_1:.2f}%")
    print("=" * 90)

    # 10-Sample Inspection Audit
    print("\nInspectable 10-Sample Audit Table on New Test Split:")
    print(f"{'Idx':<4}{'Hotel ID':<10}{'City':<16}{'CF Signal':<12}{'True':<8}{'Pred Med':<10}{'Abs Err':<10}")
    print("-" * 75)
    for i in range(10):
        row = test_sample.iloc[i]
        hid = row['hotel_id']
        city = str(row['location'])[:14]
        cf_val = test_ds.cf_signals[i][0].item()
        t_val = test_trues[i]
        p_med = test_preds_med[i]
        err = abs(t_val - p_med)
        print(f"{i+1:<4}{str(hid):<10}{city:<16}{cf_val:<12.2f}{t_val:<8.1f}{p_med:<10.2f}{err:<10.2f}")

    print("=" * 90)
    print(f"New split benchmark completed successfully in {time.time() - t0:.2f}s.")

if __name__ == "__main__":
    main()
