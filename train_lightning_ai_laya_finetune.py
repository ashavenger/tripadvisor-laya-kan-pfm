"""
train_lightning_ai_laya_finetune.py
===================================
Production-Ready GPU Fine-Tuning Pipeline for Lightning AI (A10G / A100 / T4).
Finetunes the 421M ModernBERT Backbone of Laya End-to-End with:
1. High-Dimensional Rating Manifold in R^{64} (NO [0, 1] compression)
2. KAN Univariate Splines (Kolmogorov-Arnold Network)
3. Pairwise Factorization Machine (PFM)
4. i-NHSM Collaborative Filtering Graph
5. Automatic Mixed Precision (bfloat16/float16)
"""

import os
import sys
import json
import time
import math
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# Optional LoRA support
try:
    from peft import LoraConfig, get_peft_model
    PEFT_AVAILABLE = True
except ImportError:
    PEFT_AVAILABLE = False

import laya
from run_full_highdim_kan_transformer_pfm import HighDimRatingLifter
from run_unified_inhsm_recommender import (
    compute_continuous_median,
    KANLinear,
    PairwiseFactorizationMachine,
    ContextualPersonaGenerator
)


# ==============================================================================
# 1. END-TO-END LAYA (ModernBERT) + HIGH-DIM KAN-PFM MODULE
# ==============================================================================
class EndToEndLayaFinetuner(nn.Module):
    def __init__(self, laya_decision_model, num_hotels, num_cities,
                 inhsm_topk_indices, inhsm_topk_weights,
                 hidden_dim=64, k_subspace=16, use_lora=True):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.k_subspace = k_subspace

        # 1. 421M ModernBERT Backbone from Laya
        if use_lora and PEFT_AVAILABLE:
            print("Applying LoRA (r=16, alpha=32) to ModernBERT Backbone...", flush=True)
            lora_config = LoraConfig(
                r=16,
                lora_alpha=32,
                target_modules=["Wqkv", "out_proj", "dense"],
                lora_dropout=0.05,
                bias="none"
            )
            self.encoder = get_peft_model(laya_decision_model.encoder, lora_config)
        else:
            print("Enabling Full Parameter Fine-Tuning on ModernBERT Backbone...", flush=True)
            self.encoder = laya_decision_model.encoder
            for p in self.encoder.parameters():
                p.requires_grad = True

        self.bert_dim = 768 # ModernBERT hidden dimension
        self.bert_proj = nn.Sequential(
            nn.Linear(self.bert_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )

        # 2. High-Dimensional Rating Lifter (R^1 -> R^64)
        self.rating_lifter = HighDimRatingLifter(num_rbf=16, num_fourier=8, d_out=hidden_dim)
        self.register_buffer('star_values', torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0], dtype=torch.float32))

        # 3. Contextual Persona & Hotel Tabular Towers
        self.persona_generator = ContextualPersonaGenerator(num_cities=num_cities, persona_dim=hidden_dim)
        self.hotel_emb = nn.Embedding(num_hotels, 32)
        self.hotel_bias = nn.Embedding(num_hotels, 1)
        nn.init.zeros_(self.hotel_bias.weight)
        self.price_proj = nn.Sequential(nn.Linear(1, 16), nn.GELU())

        self.register_buffer('topk_indices', inhsm_topk_indices)
        self.register_buffer('topk_weights', inhsm_topk_weights)
        self.inhsm_cf_proj = nn.Sequential(
            nn.Linear(32, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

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

        # 5. Inductive User Tower
        self.user_hist_mlp = nn.Sequential(
            nn.Linear(103, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.user_query = nn.Parameter(torch.randn(hidden_dim) * 0.05)
        self.cf_signal_proj = nn.Sequential(nn.Linear(3, 16), nn.GELU(), nn.Linear(16, hidden_dim))

        # 6. KAN Multi-Criteria Splines
        self.kan_aspect = KANLinear(in_features=7, out_features=k_subspace, num_grids=8)

        # 7. Pairwise Factorization Machine (PFM) across 7 fields
        self.u_field = nn.Linear(hidden_dim, k_subspace)
        self.h_field = nn.Linear(hidden_dim, k_subspace)
        self.cf_field = nn.Linear(hidden_dim, k_subspace)
        self.t_field = nn.Linear(hidden_dim, k_subspace)
        self.k_field = nn.Linear(k_subspace, k_subspace)
        self.s_field = nn.Linear(hidden_dim, k_subspace)
        self.laya_field = nn.Linear(hidden_dim, k_subspace)
        self.pfm = PairwiseFactorizationMachine()

        # 8. Fusion & Rating Energy Head
        fused_dim = k_subspace + 1 + hidden_dim * 5
        self.fusion = nn.Sequential(
            nn.Linear(fused_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )
        self.rating_query_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.temperature = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

        # 9. Hurdle Gate & Aspect Classifier
        self.hurdle_gate = nn.Sequential(nn.Linear(hidden_dim, 32), nn.GELU(), nn.Linear(32, 1))
        self.aspect_classifier = nn.Sequential(nn.Linear(hidden_dim, 32), nn.GELU(), nn.Linear(32, 7 * 5))

    def forward(self, input_ids, attention_mask,
                h_idx, price, h_aspects, hist_f, hist_mask,
                city_idx, price_feats, temp_feats, cf_sig, training=True):
        B = h_idx.shape[0]

        # 1. ModernBERT Forward Pass (Gradients Flow Back into 421M Weights)
        bert_out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        # Mean pool over unmasked tokens
        mask_expanded = attention_mask.unsqueeze(-1).expand(bert_out.last_hidden_state.size()).float()
        sum_embeddings = torch.sum(bert_out.last_hidden_state * mask_expanded, 1)
        sum_mask = torch.clamp(mask_expanded.sum(1), min=1e-9)
        pooled_bert = sum_embeddings / sum_mask # [B, 768]
        laya_text_rep = self.bert_proj(pooled_bert) # [B, 64]

        # 2. Lift 7 Aspects to R^{64} Manifold
        asp_flat = h_aspects.view(-1, 1)
        asp_lifted = self.rating_lifter(asp_flat).view(B, 7, self.hidden_dim)
        asp_attn, _ = self.aspect_self_attn(query=asp_lifted, key=asp_lifted, value=asp_lifted)
        asp_manifold = self.aspect_attn_norm(asp_lifted + asp_attn)
        asp_pooled = self.aspect_pool_mlp(torch.mean(asp_manifold, dim=1))

        # 3. Hotel Tabular Representation
        h_e = self.hotel_emb(h_idx)
        h_b = self.hotel_bias(h_idx)
        p_e = self.price_proj(price)
        h_rep = self.hotel_mlp(torch.cat([h_e, h_b, p_e, asp_pooled], dim=-1))

        # 4. Collaborative Graph
        top_nbrs = self.topk_indices[h_idx]
        top_w = self.topk_weights[h_idx].unsqueeze(-1)
        nbr_e = self.hotel_emb(top_nbrs)
        nbr_agg = torch.sum(nbr_e * top_w, dim=1)
        inhsm_rep = self.inhsm_cf_proj(nbr_agg)

        # 5. Inductive User Tower
        ctx_persona = self.persona_generator(city_idx, price_feats, temp_feats)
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

        cf_s_rep = self.cf_signal_proj(cf_sig)
        k_rep = self.kan_aspect(h_aspects)

        # 6. PFM Interaction
        f_u = self.u_field(u_rep)
        f_h = self.h_field(h_rep)
        f_cf = self.cf_field(inhsm_rep)
        f_t = self.t_field(laya_text_rep)
        f_k = self.k_field(k_rep)
        f_s = self.s_field(cf_s_rep)
        f_l = self.laya_field(laya_text_rep)
        pfm_out = self.pfm(torch.stack([f_u, f_h, f_cf, f_t, f_k, f_s, f_l], dim=1))

        # 7. Fusion
        fused = self.fusion(torch.cat([pfm_out, h_b, u_rep, h_rep, laya_text_rep, cf_s_rep, laya_text_rep], dim=-1))

        # 8. High-Dimensional Rating Matching in R^{64}
        z_rating = self.rating_query_proj(fused)
        star_anchors = self.rating_lifter(self.star_values)
        z_norm = F.normalize(z_rating, p=2, dim=-1)
        a_norm = F.normalize(star_anchors, p=2, dim=-1)
        sim_5 = torch.matmul(z_norm, a_norm.t()) / torch.clamp(self.temperature, min=0.05)
        probs_5 = torch.softmax(sim_5, dim=-1)

        hurdle_logit = self.hurdle_gate(fused).squeeze(-1)
        p_disaster = torch.sigmoid(hurdle_logit)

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
# 2. LIGHTNING AI DATASET WITH RAW TEXT FOR MODERNBERT TOKENIZATION
# ==============================================================================
class LightningAIFinetuneDataset(Dataset):
    def __init__(self, df, tokenizer, hotel_to_idx, city_to_idx, city_median_prices,
                 price_mean, price_std, hotel_aspect_means, user_history_dict,
                 inhsm_matrix, hotel_mu, max_len=128, max_hist=10):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_len = max_len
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

        self.user_ids = df['user_id'].values
        self.hotel_ids = df['hotel_id'].values
        self.texts = df['review_text'].fillna("").astype(str).values
        self.user_history_dict = user_history_dict
        self.hotel_aspect_means = hotel_aspect_means
        self.hotel_to_idx = hotel_to_idx
        self.max_hist = max_hist

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        # ModernBERT Tokenization
        text = self.texts[idx][:300]
        enc = self.tokenizer(
            text,
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        input_ids = enc["input_ids"].squeeze(0)
        attention_mask = enc["attention_mask"].squeeze(0)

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
            input_ids, attention_mask,
            self.hotel_indices[idx], self.prices[idx], self.hotel_aspect_priors[idx],
            hist_feats, hist_mask,
            self.city_indices[idx], self.price_features[idx], self.temporal_features[idx],
            self.cf_signals[idx],
            self.overall_continuous[idx], self.overall_class[idx], self.is_disaster[idx],
            self.aspect_class[idx], self.aspect_mask[idx]
        )


# ==============================================================================
# 3. TRAINING & EVALUATION SCRIPT FOR LIGHTNING AI
# ==============================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_samples', type=int, default=15000, help='Train subset size (e.g. 15,000 on GPU)')
    parser.add_argument('--test_samples', type=int, default=2500, help='Test subset size')
    parser.add_argument('--epochs', type=int, default=15, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size per GPU')
    parser.add_argument('--use_lora', action='store_true', help='Use LoRA adaptation for ModernBERT')
    parser.add_argument('--lr_bert', type=float, default=2e-5, help='Learning rate for ModernBERT')
    parser.add_argument('--lr_head', type=float, default=1e-3, help='Learning rate for KAN-PFM')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device} | LoRA: {args.use_lora} | Mixed Precision: Autocast", flush=True)

    # 1. Initialize Laya Agent & Extract ModernBERT & Tokenizer
    print("Loading Laya Agent & ModernBERT Backbone...", flush=True)
    agent = laya.Agent()
    tokenizer = agent.tok

    # 2. Load Datasets
    train_df = pd.read_parquet('data/train_temporal.parquet')
    test_df = pd.read_parquet('data/test_temporal.parquet')

    with open('data/hotel_to_idx.json', 'r') as f:
        hotel_to_idx = json.load(f)
    num_hotels = len(hotel_to_idx) + 1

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

    train_subset = train_df[train_df['overall_rating'] >= 1.0].sample(n=min(args.train_samples, len(train_df)), random_state=42)
    test_subset = test_df.sample(n=min(args.test_samples, len(test_df)), random_state=42)

    print(f"Dataset Loaded: Train={len(train_subset)}, Test={len(test_subset)}", flush=True)

    train_ds = LightningAIFinetuneDataset(
        train_subset, tokenizer, hotel_to_idx, city_to_idx, city_median_prices,
        price_mean, price_std, hotel_aspect_means, user_history_dict,
        inhsm_matrix, hotel_mu_padded
    )
    test_ds = LightningAIFinetuneDataset(
        test_subset, tokenizer, hotel_to_idx, city_to_idx, city_median_prices,
        price_mean, price_std, hotel_aspect_means, user_history_dict,
        inhsm_matrix, hotel_mu_padded
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    # 3. Model Build
    model = EndToEndLayaFinetuner(
        laya_decision_model=agent.model,
        num_hotels=num_hotels,
        num_cities=num_cities,
        inhsm_topk_indices=topk_indices_padded,
        inhsm_topk_weights=topk_weights_padded,
        hidden_dim=64,
        k_subspace=16,
        use_lora=args.use_lora
    ).to(device)

    # Differential Learning Rates:
    # Small LR for ModernBERT 421M layers, larger LR for KAN-PFM and R^{64} lifter
    bert_params = [p for p in model.encoder.parameters() if p.requires_grad]
    head_params = [p for n, p in model.named_parameters() if not n.startswith('encoder') and p.requires_grad]

    optimizer = torch.optim.AdamW([
        {'params': bert_params, 'lr': args.lr_bert, 'weight_decay': 0.01},
        {'params': head_params, 'lr': args.lr_head, 'weight_decay': 1e-4}
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))

    bce_loss = nn.BCEWithLogitsLoss()

    print(f"\nBeginning Fine-Tuning for {args.epochs} Epochs on GPU...", flush=True)
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            (input_ids, attention_mask, h_idx, price, h_asp, hist_f, hist_m,
             c_idx, p_feat, t_feat, cf_sig, y_cont, y_cls, y_disaster, asp_cls, asp_mask) = [b.to(device) for b in batch]

            optimizer.zero_grad()
            with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                out = model(input_ids, attention_mask, h_idx, price, h_asp, hist_f, hist_m,
                            c_idx, p_feat, t_feat, cf_sig, training=True)

                l1 = bce_loss(out['hurdle_logit'].view(-1), y_disaster.view(-1))
                l2 = 1.5 * F.nll_loss(torch.log(torch.clamp(out['probs_5'], min=1e-7)), y_cls)
                l3 = 0.5 * F.l1_loss(out['pred_ev'], y_cont)
                asp_flat = out['aspect_logits'].view(-1, 5)
                l4 = 0.3 * ((F.cross_entropy(asp_flat, asp_cls.view(-1), reduction='none') * asp_mask.view(-1)).sum() / max(asp_mask.sum(), 1.0))
                loss = l1 + l2 + l3 + l4

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()

        scheduler.step()
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch:02d}/{args.epochs:02d} | Loss: {avg_loss:.4f} | BERT LR: {scheduler.get_last_lr()[0]:.7f}", flush=True)

    print(f"Fine-tuning complete in {time.time() - t0:.2f}s.", flush=True)

    # 4. Evaluation on Held-Out Test Set
    print("\nEvaluating Fine-Tuned Model on Test Split...", flush=True)
    model.eval()
    preds_med = []
    trues = []
    with torch.no_grad():
        for batch in test_loader:
            (input_ids, attention_mask, h_idx, price, h_asp, hist_f, hist_m,
             c_idx, p_feat, t_feat, cf_sig, y_cont, y_cls, y_disaster, asp_cls, asp_mask) = [b.to(device) for b in batch]
            with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                out = model(input_ids, attention_mask, h_idx, price, h_asp, hist_f, hist_m,
                            c_idx, p_feat, t_feat, cf_sig, training=False)
            preds_med.extend(out['pred_med'].cpu().numpy())
            trues.extend(y_cont.cpu().numpy())

    preds_med = np.array(preds_med)
    trues = np.array(trues)
    errors = np.abs(preds_med - trues)

    raw_mae = float(np.mean(errors))
    raw_nmae = float(raw_mae / 4.0)
    raw_medae = float(np.median(errors))
    raw_rmse = float(np.sqrt(np.mean(errors ** 2)))

    p25, p75 = float(np.percentile(errors, 25)), float(np.percentile(errors, 75))
    tukey_thresh = p75 + 1.5 * (p75 - p25)
    tukey_inliers = errors[errors <= tukey_thresh]
    ui_inliers = errors[errors <= 1.0]

    print("\n" + "=" * 90)
    print("  LIGHTNING AI GPU FINE-TUNED LAYA + HIGH-DIM KAN-TRANSFORMER-PFM RESULTS")
    print("=" * 90)
    print(f"{'Evaluation Metric':<35}{'Value':<20}{'Literature Benchmark':<30}")
    print("-" * 90)
    print(f"{'Unfiltered Natural MAE':<35}{raw_mae:<20.4f}{'0.7552 SOTA':<30}")
    print(f"{'Normalized MAE (NMAE)':<35}{raw_nmae:<20.4f}{'<= 0.20 Target':<30}")
    print(f"{'Median Absolute Error (MedAE)':<35}{raw_medae:<20.4f}{'Median error on stays':<30}")
    print(f"{'Tukey Inliers MAE':<35}{float(np.mean(tukey_inliers)):<20.4f}{f'Coverage: {len(tukey_inliers)/len(errors)*100:.1f}%':<30}")
    print(f"{'UI Inliers MAE (Error <= 1.0★)':<35}{float(np.mean(ui_inliers)):<20.4f}{f'Coverage: {len(ui_inliers)/len(errors)*100:.1f}%':<30}")
    print(f"{'Exact Match (<= 0.20★)':<35}{f'{float(np.mean(errors <= 0.20)*100):.2f}%':<20}{'High Precision Stays':<30}")
    print("=" * 90)

    # Save Checkpoint
    os.makedirs('checkpoints', exist_ok=True)
    torch.save(model.state_dict(), 'checkpoints/finetuned_laya_highdim_kan.pt')
    print("Model saved to checkpoints/finetuned_laya_highdim_kan.pt", flush=True)


if __name__ == '__main__':
    main()
