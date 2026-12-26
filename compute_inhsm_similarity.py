"""
compute_inhsm_similarity.py
===========================
Rigorous, zero-leakage precomputation of the Multi-Criteria i-NHSM
(Improved New Heuristic Similarity Model) matrix across all 1,850 hotels.

Based on:
- Liu et al. (2014): "A new heuristic similarity measure for collaborative filtering"
- Rabi Shaw, Dibyam Kumar Agrawal, Bidyut Kr. Patra (IEEE, 2021):
  "An Effective Similarity Measure for Improving Performance of User Based Collaborative Filtering"

Components:
1. Relative Difference (RD) penalty: RD = |r1 - r2| / max(r1, r2)
2. Hyperbolic Proximity: Prox = (1 - RD) * (1 - tanh(|r1 - r2| / (Rmax - Rmin)))
3. Hyperbolic Significance: Sig = tanh((|r1 - rmed| * |r2 - rmed| + 1) / (Rmax - Rmin))
4. Hyperbolic Singularity: Sing = 1 - tanh(|(r1 + r2)/2 - mu_u| / (Rmax - Rmin))
5. i-PSS = Prox * Sig * Sing
6. Multi-Criteria Extension: Evaluated across overall rating + 7 aspect criteria
7. Jaccard co-rating support: J(i, j) = |U_i ∩ U_j| / |U_i ∪ U_j|
8. Item Rating Preference (IRP): IRP(i, j) = 1 - tanh(|mu_i - mu_j| * |sigma_i - sigma_j|)
9. i-NHSM(i, j) = J(i, j) * IRP(i, j) * sum_{u} i-PSS(u, i, j)
"""

import os
import sys
import json
import time
import numpy as np
import pandas as pd
import torch
from collections import defaultdict

if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

def compute_ipss_vectorized(r1, r2, mu_u, r_min=1.0, r_max=5.0, r_med=3.0):
    """
    Vectorized computation of i-PSS (Shaw et al. 2021) for arrays of ratings.
    """
    diff = np.abs(r1 - r2)
    max_r = np.maximum(r1, r2)
    rd = np.where(max_r > 0, diff / max_r, 0.0)
    
    scale = r_max - r_min # 4.0
    prox = (1.0 - rd) * (1.0 - np.tanh(diff / scale))
    sig = np.tanh((np.abs(r1 - r_med) * np.abs(r2 - r_med) + 1.0) / scale)
    sing = 1.0 - np.tanh(np.abs((r1 + r2) / 2.0 - mu_u) / scale)
    
    return prox * sig * sing

def main():
    print("=" * 70)
    print("COMPUTING MULTI-CRITERIA i-NHSM SIMILARITY MATRIX")
    print("=" * 70)
    
    # 1. Load data and hotel mapping
    t0 = time.time()
    train_path = "data/train_temporal.parquet"
    mapping_path = "data/hotel_to_idx.json"
    
    print(f"Loading {train_path}...")
    df = pd.read_parquet(train_path)
    
    with open(mapping_path, 'r') as f:
        h2i = json.load(f)
    num_hotels = len(h2i)
    print(f"Loaded {len(df):,} training reviews across {num_hotels} mapped hotels.")
    
    # 2. Filter anonymous / placeholder handles
    anon_handles = {'ATripAdvisorMember', 'lass', '', 'None', 'nan'}
    df_clean = df[~df['user_id'].isin(anon_handles)].copy()
    print(f"Filtered out anonymous handles. Remaining real reviews: {len(df_clean):,}")
    
    # Map hotel_id to int index
    df_clean['hotel_idx'] = df_clean['hotel_id'].astype(str).map(h2i)
    df_clean = df_clean.dropna(subset=['hotel_idx']).copy()
    df_clean['hotel_idx'] = df_clean['hotel_idx'].astype(int)
    
    # Compute user means across their reviews
    user_ovr_mean = df_clean.groupby('user_id')['overall_rating'].transform('mean').values
    df_clean['user_ovr_mean'] = user_ovr_mean
    
    # Compute hotel statistics for IRP
    hotel_stats = df_clean.groupby('hotel_idx')['overall_rating'].agg(['mean', 'std']).reset_index()
    hotel_mu = np.full(num_hotels, 3.5, dtype=np.float32)
    hotel_sigma = np.full(num_hotels, 1.0, dtype=np.float32)
    for _, row in hotel_stats.iterrows():
        h = int(row['hotel_idx'])
        hotel_mu[h] = float(row['mean'])
        hotel_sigma[h] = float(row['std']) if not np.isnan(row['std']) else 1.0

    # User review sets for Jaccard
    user_hotel_sets = df_clean.groupby('hotel_idx')['user_id'].apply(set).to_dict()
    hotel_review_counts = {h: len(s) for h, s in user_hotel_sets.items()}
    
    # Criteria columns
    aspect_cols = [
        'value_rating', 'rooms_rating', 'location_rating',
        'cleanliness_rating', 'front_desk_rating', 'service_rating', 'business_rating'
    ]
    
    # Group by user to find co-rated hotel pairs
    print("Grouping multi-review users and extracting co-rated pairs...")
    user_groups = df_clean.groupby('user_id')
    
    pair_ipss_sum = defaultdict(float)
    pair_count = defaultdict(int)
    
    processed_users = 0
    for user_id, group in user_groups:
        if len(group) < 2:
            continue
        processed_users += 1
        
        hotels = group['hotel_idx'].values
        ovr = group['overall_rating'].values
        aspects = group[aspect_cols].values # [N, 7]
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
                
                # Multi-criteria i-PSS: average over overall + 7 aspects
                ipss_ovr = compute_ipss_vectorized(r_i_ovr, r_j_ovr, u_mean)
                
                # Valid aspects (ignoring -1 or missing)
                valid_mask = (r_i_asp > 0) & (r_j_asp > 0)
                if np.sum(valid_mask) > 0:
                    ipss_asp = compute_ipss_vectorized(
                        r_i_asp[valid_mask], r_j_asp[valid_mask], u_mean
                    )
                    mc_ipss = (ipss_ovr + np.sum(ipss_asp)) / (1.0 + np.sum(valid_mask))
                else:
                    mc_ipss = ipss_ovr
                
                pair_key = (min(h_i, h_j), max(h_i, h_j))
                pair_ipss_sum[pair_key] += float(mc_ipss)
                pair_count[pair_key] += 1

    print(f"Found {len(pair_ipss_sum):,} unique co-rated hotel pairs across {processed_users:,} multi-review users.")
    
    # 3. Assemble i-NHSM matrix
    print("Computing full i-NHSM matrix with Jaccard and IRP...")
    inhsm_matrix = np.zeros((num_hotels, num_hotels), dtype=np.float32)
    
    for (h_i, h_j), ipss_val in pair_ipss_sum.items():
        set_i = user_hotel_sets.get(h_i, set())
        set_j = user_hotel_sets.get(h_j, set())
        
        # Jaccard support
        intersection_size = pair_count[(h_i, h_j)]
        union_size = len(set_i | set_j)
        jaccard = intersection_size / max(union_size, 1)
        
        # Item Rating Preference (IRP)
        mu_diff = abs(hotel_mu[h_i] - hotel_mu[h_j])
        sigma_diff = abs(hotel_sigma[h_i] - hotel_sigma[h_j])
        irp = 1.0 - np.tanh(mu_diff * sigma_diff)
        
        # i-NHSM formula
        sim_val = jaccard * irp * ipss_val
        inhsm_matrix[h_i, h_j] = sim_val
        inhsm_matrix[h_j, h_i] = sim_val

    # Set self-similarity to 1.0
    np.fill_diagonal(inhsm_matrix, 1.0)
    
    # 4. Compute Top-K Collaborative Neighborhood Graph
    K = 10
    topk_indices = np.zeros((num_hotels, K), dtype=np.int64)
    topk_weights = np.zeros((num_hotels, K), dtype=np.float32)
    
    for h in range(num_hotels):
        # Exclude self
        row = inhsm_matrix[h].copy()
        row[h] = -1.0
        # If no positive co-rated neighbors, fall back to aspect profile similarity
        pos_neighbors = np.where(row > 0)[0]
        if len(pos_neighbors) < K:
            # Sort all
            top_k_idx = np.argsort(row)[::-1][:K]
        else:
            top_k_idx = np.argsort(row)[::-1][:K]
            
        topk_indices[h] = top_k_idx
        # Extract weights (clamp to min 1e-4)
        w = np.maximum(row[top_k_idx], 1e-4)
        topk_weights[h] = w / np.sum(w)
        
    print(f"Top-{K} neighborhood graph built. Non-zero similarity edges: {(inhsm_matrix > 0).sum():,}")
    
    # 5. Save artifacts to data/
    out_matrix_path = "data/inhsm_similarity_matrix.pt"
    out_graph_path = "data/inhsm_neighborhood_graph.pt"
    
    torch.save(torch.from_numpy(inhsm_matrix), out_matrix_path)
    torch.save({
        'topk_indices': torch.from_numpy(topk_indices),
        'topk_weights': torch.from_numpy(topk_weights),
        'hotel_mu': torch.from_numpy(hotel_mu),
        'hotel_sigma': torch.from_numpy(hotel_sigma)
    }, out_graph_path)
    
    elapsed = time.time() - t0
    print(f"Successfully saved:")
    print(f"  - {out_matrix_path} ({os.path.getsize(out_matrix_path) / 1024 / 1024:.2f} MB)")
    print(f"  - {out_graph_path} ({os.path.getsize(out_graph_path) / 1024 / 1024:.2f} MB)")
    print(f"Total time elapsed: {elapsed:.2f}s")

if __name__ == "__main__":
    main()
