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
# 1. SHARED MULTIMODAL FEATURE EXTRACTOR
# ==============================================================================
class SharedBackbone(nn.Module):
    """
    Extracts dense multimodal representations combining:
    - Hotel ID Embedding (32-d) + Bias (1-d) + Price projection (16-d)
    - 7 Historical Empirical Aspect Priors (16-d)
    - Inductive User Past Residual History (64-d)
    - Transformer Multi-token Text Cross-Attention (64-d)
    Total output dimension: 128
    """
    def __init__(self, num_hotels, hotel_tokens_tensor, hidden_dim=64):
        super().__init__()
        self.register_buffer('hotel_tokens', hotel_tokens_tensor)
        self.hotel_emb = nn.Embedding(num_hotels, 32)
        self.hotel_bias = nn.Embedding(num_hotels, 1)
        nn.init.zeros_(self.hotel_bias.weight)
        self.price_proj = nn.Sequential(nn.Linear(1, 16), nn.GELU())
        self.aspect_proj = nn.Sequential(nn.Linear(7, 16), nn.GELU())

        self.hotel_mlp = nn.Sequential(
            nn.Linear(32 + 1 + 16 + 16, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # User Tower
        self.template_u = nn.Parameter(torch.randn(hidden_dim) * 0.05)
        self.user_hist_mlp = nn.Sequential(
            nn.Linear(103, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.user_query = nn.Parameter(torch.randn(hidden_dim) * 0.05)

        # Transformer Cross-Attention: User queries Hotel 8-token text
        self.text_proj = nn.Linear(384, hidden_dim)
        self.cross_attn = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=4, batch_first=True)
        self.attn_norm = nn.LayerNorm(hidden_dim)

        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 3, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, 128),
            nn.LayerNorm(128)
        )

    def forward(self, h_idx, price, h_aspects, hist_f, hist_mask, training=True):
        # 1. Hotel Tabular
        h_e = self.hotel_emb(h_idx)
        h_b = self.hotel_bias(h_idx)
        p_e = self.price_proj(price)
        a_e = self.aspect_proj(h_aspects)
        h_rep = self.hotel_mlp(torch.cat([h_e, h_b, p_e, a_e], dim=-1))

        # 2. Inductive User
        B, max_h, _ = hist_f.shape
        hist_reps = self.user_hist_mlp(hist_f)
        scores = torch.einsum('bmd,d->bm', hist_reps, self.user_query) / (64 ** 0.5)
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

        # 4. Fused Representation
        fused = self.fusion(torch.cat([h_rep, u_rep, t_rep], dim=-1))
        return fused, h_b


# ==============================================================================
# 2. SYSTEM 1: OPTION A (TWO-STAGE HURDLE MODEL)
# ==============================================================================
class HurdleModel(nn.Module):
    """
    Stage 1: Anomaly Hurdle Gate P(Disaster <= 2 stars)
    Stage 2: Low-Star Specialist (1..2 stars) & High-Star Specialist (3..5 stars)
    """
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        # Hurdle Gate: Binary classifier with Focal Loss for 1-2 vs 3-5 stars
        self.hurdle_gate = nn.Sequential(
            nn.Linear(128, 32),
            nn.GELU(),
            nn.Linear(32, 1)
        )
        # Specialist 1: Disaster Submodel (outputs logits for 1 vs 2 stars)
        self.disaster_expert = nn.Sequential(
            nn.Linear(128, 32),
            nn.GELU(),
            nn.Linear(32, 2)
        )
        # Specialist 2: Quality Submodel (outputs logits for 3, 4, 5 stars)
        self.quality_expert = nn.Sequential(
            nn.Linear(128, 32),
            nn.GELU(),
            nn.Linear(32, 3)
        )

    def forward(self, h_idx, price, h_aspects, hist_f, hist_mask, training=True):
        feats, h_b = self.backbone(h_idx, price, h_aspects, hist_f, hist_mask, training=training)

        hurdle_logit = self.hurdle_gate(feats).squeeze(-1) # [B]
        p_disaster = torch.sigmoid(hurdle_logit) # [B], P(y <= 2)

        disaster_logits = self.disaster_expert(feats) # [B, 2] (stars 1, 2)
        disaster_probs = torch.softmax(disaster_logits, dim=-1)

        quality_logits = self.quality_expert(feats) # [B, 3] (stars 3, 4, 5)
        quality_probs = torch.softmax(quality_logits, dim=-1)

        # Joint 5-star probability distribution:
        # P(1) = P(disaster) * P(1|disaster)
        # P(2) = P(disaster) * P(2|disaster)
        # P(3) = (1 - P(disaster)) * P(3|quality)
        # P(4) = (1 - P(disaster)) * P(4|quality)
        # P(5) = (1 - P(disaster)) * P(5|quality)
        p_d = p_disaster.unsqueeze(1)
        p_q = (1.0 - p_disaster).unsqueeze(1)

        p1_2 = p_d * disaster_probs
        p3_5 = p_q * quality_probs
        probs_5 = torch.cat([p1_2, p3_5], dim=-1) # [B, 5]

        star_vals = torch.arange(1.0, 6.0, device=feats.device).view(1, 5)
        pred_ev = torch.sum(probs_5 * star_vals, dim=-1)

        # Continuous median
        cdf = torch.cumsum(probs_5, dim=-1)
        B = probs_5.shape[0]
        medians = torch.zeros(B, device=feats.device)
        p_np, c_np = probs_5.detach().cpu().numpy(), cdf.detach().cpu().numpy()
        for b in range(B):
            idx = np.where(c_np[b] >= 0.5)[0][0]
            frac = (0.5 - (c_np[b, idx-1] if idx > 0 else 0.0)) / max(p_np[b, idx], 1e-6)
            med = (idx + 1.0) + (frac - 0.5)
            medians[b] = float(np.clip(med, 1.0, 5.0))

        return {
            'hurdle_logit': hurdle_logit,
            'p_disaster': p_disaster,
            'probs_5': probs_5,
            'pred_ev': pred_ev,
            'pred_med': medians
        }


# ==============================================================================
# 3. SYSTEM 2: OPTION B (5-EXPERT RATING-MoE)
# ==============================================================================
class RatingMoEModel(nn.Module):
    """
    5 Rating-Specific Expert Networks + Gating Router
    """
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        # 5 Specialized Experts
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(128, 32), nn.GELU(), nn.Linear(32, 1)) for _ in range(5)
        ])
        # Gating Router: Computes mixture weights over the 5 experts
        self.router = nn.Sequential(
            nn.Linear(128, 32),
            nn.GELU(),
            nn.Linear(32, 5)
        )

    def forward(self, h_idx, price, h_aspects, hist_f, hist_mask, training=True):
        feats, h_b = self.backbone(h_idx, price, h_aspects, hist_f, hist_mask, training=training)

        # Route weights
        gate_logits = self.router(feats) # [B, 5]
        gate_weights = torch.softmax(gate_logits, dim=-1) # [B, 5]

        # Each expert outputs an energy / affinity score for its assigned star
        expert_scores = torch.cat([e(feats) for e in self.experts], dim=-1) # [B, 5]

        # Normalized probability via softmax over routed scores
        probs_5 = torch.softmax(gate_weights * expert_scores, dim=-1)
        star_vals = torch.arange(1.0, 6.0, device=feats.device).view(1, 5)
        pred_ev = torch.sum(probs_5 * star_vals, dim=-1)

        cdf = torch.cumsum(probs_5, dim=-1)
        B = probs_5.shape[0]
        medians = torch.zeros(B, device=feats.device)
        p_np, c_np = probs_5.detach().cpu().numpy(), cdf.detach().cpu().numpy()
        for b in range(B):
            idx = np.where(c_np[b] >= 0.5)[0][0]
            frac = (0.5 - (c_np[b, idx-1] if idx > 0 else 0.0)) / max(p_np[b, idx], 1e-6)
            med = (idx + 1.0) + (frac - 0.5)
            medians[b] = float(np.clip(med, 1.0, 5.0))

        return {
            'gate_weights': gate_weights,
            'probs_5': probs_5,
            'pred_ev': pred_ev,
            'pred_med': medians
        }


# ==============================================================================
# 4. SYSTEM 3: HYBRID 1 (OPTION A -> OPTION B: HURDLE-GATED MoE)
# ==============================================================================
class HurdleGatedMoE(nn.Module):
    """
    Hybrid 1 (Option A -> Option B):
    1. Hurdle Gate separates Disasters (<=2) from Normal (>=3).
    2. Low MoE handles 1-2 stars; High MoE handles 3-4-5 stars.
    """
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.hurdle_gate = nn.Sequential(nn.Linear(128, 32), nn.GELU(), nn.Linear(32, 1))

        # Low MoE (2 experts: 1-star, 2-star) + 2-way Router
        self.low_experts = nn.ModuleList([nn.Sequential(nn.Linear(128, 32), nn.GELU(), nn.Linear(32, 1)) for _ in range(2)])
        self.low_router = nn.Sequential(nn.Linear(128, 16), nn.GELU(), nn.Linear(16, 2))

        # High MoE (3 experts: 3-star, 4-star, 5-star) + 3-way Router
        self.high_experts = nn.ModuleList([nn.Sequential(nn.Linear(128, 32), nn.GELU(), nn.Linear(32, 1)) for _ in range(3)])
        self.high_router = nn.Sequential(nn.Linear(128, 16), nn.GELU(), nn.Linear(16, 3))

    def forward(self, h_idx, price, h_aspects, hist_f, hist_mask, training=True):
        feats, h_b = self.backbone(h_idx, price, h_aspects, hist_f, hist_mask, training=training)

        hurdle_logit = self.hurdle_gate(feats).squeeze(-1)
        p_disaster = torch.sigmoid(hurdle_logit).unsqueeze(1) # [B, 1]

        # Low MoE
        low_w = torch.softmax(self.low_router(feats), dim=-1) # [B, 2]
        low_scores = torch.cat([e(feats) for e in self.low_experts], dim=-1)
        low_probs = torch.softmax(low_w * low_scores, dim=-1)

        # High MoE
        high_w = torch.softmax(self.high_router(feats), dim=-1) # [B, 3]
        high_scores = torch.cat([e(feats) for e in self.high_experts], dim=-1)
        high_probs = torch.softmax(high_w * high_scores, dim=-1)

        probs_5 = torch.cat([p_disaster * low_probs, (1.0 - p_disaster) * high_probs], dim=-1)

        star_vals = torch.arange(1.0, 6.0, device=feats.device).view(1, 5)
        pred_ev = torch.sum(probs_5 * star_vals, dim=-1)

        cdf = torch.cumsum(probs_5, dim=-1)
        B = probs_5.shape[0]
        medians = torch.zeros(B, device=feats.device)
        p_np, c_np = probs_5.detach().cpu().numpy(), cdf.detach().cpu().numpy()
        for b in range(B):
            idx = np.where(c_np[b] >= 0.5)[0][0]
            frac = (0.5 - (c_np[b, idx-1] if idx > 0 else 0.0)) / max(p_np[b, idx], 1e-6)
            med = (idx + 1.0) + (frac - 0.5)
            medians[b] = float(np.clip(med, 1.0, 5.0))

        return {
            'hurdle_logit': hurdle_logit,
            'p_disaster': p_disaster.squeeze(-1),
            'probs_5': probs_5,
            'pred_ev': pred_ev,
            'pred_med': medians
        }


# ==============================================================================
# 5. SYSTEM 4: HYBRID 2 (OPTION B -> OPTION A: MoE WITH HURDLE ARBITRATOR)
# ==============================================================================
class MoEHurdleArbitrator(nn.Module):
    """
    Hybrid 2 (Option B -> Option A):
    1. 5-Expert MoE generates full spectrum affinity scores.
    2. Hurdle Arbitrator calculates risk magnitude between disaster and excellence,
       dynamically suppressing majority false positives.
    """
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.experts = nn.ModuleList([nn.Sequential(nn.Linear(128, 32), nn.GELU(), nn.Linear(32, 1)) for _ in range(5)])
        self.router = nn.Sequential(nn.Linear(128, 32), nn.GELU(), nn.Linear(32, 5))
        # Arbitrator: Takes the 5 expert scores and outputs a calibrated threshold shift
        self.arbitrator = nn.Sequential(
            nn.Linear(5 + 128, 32),
            nn.GELU(),
            nn.Linear(32, 5)
        )

    def forward(self, h_idx, price, h_aspects, hist_f, hist_mask, training=True):
        feats, h_b = self.backbone(h_idx, price, h_aspects, hist_f, hist_mask, training=training)

        gate_w = torch.softmax(self.router(feats), dim=-1)
        raw_scores = torch.cat([e(feats) for e in self.experts], dim=-1) # [B, 5]

        # Hurdle Arbitrator adjusts the scores to penalize majority false positives
        arb_shift = self.arbitrator(torch.cat([raw_scores, feats], dim=-1))
        calibrated_scores = raw_scores + arb_shift

        probs_5 = torch.softmax(gate_w * calibrated_scores, dim=-1)
        star_vals = torch.arange(1.0, 6.0, device=feats.device).view(1, 5)
        pred_ev = torch.sum(probs_5 * star_vals, dim=-1)

        cdf = torch.cumsum(probs_5, dim=-1)
        B = probs_5.shape[0]
        medians = torch.zeros(B, device=feats.device)
        p_np, c_np = probs_5.detach().cpu().numpy(), cdf.detach().cpu().numpy()
        for b in range(B):
            idx = np.where(c_np[b] >= 0.5)[0][0]
            frac = (0.5 - (c_np[b, idx-1] if idx > 0 else 0.0)) / max(p_np[b, idx], 1e-6)
            med = (idx + 1.0) + (frac - 0.5)
            medians[b] = float(np.clip(med, 1.0, 5.0))

        return {
            'probs_5': probs_5,
            'pred_ev': pred_ev,
            'pred_med': medians
        }


# ==============================================================================
# 6. DATASET & TRAINER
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
        # Binary target: 1 if disaster (<=2 stars), 0 if quality (>=3 stars)
        self.is_disaster = torch.tensor((raw_overall <= 2.0).astype(np.float32), dtype=torch.float32)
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
            self.is_disaster[idx]
        )


def train_and_eval_architecture(arch_name='hurdle', epochs=10):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("\n" + "=" * 85)
    print(f"  BENCHMARKING ARCHITECTURE: [{arch_name.upper()}] ({epochs} Epochs)")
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

    # 50 samples per star (250 total) for balanced star evaluation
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

    backbone = SharedBackbone(num_hotels=num_hotels, hotel_tokens_tensor=hotel_tokens, hidden_dim=64).to(device)

    if arch_name == 'option_a': # Hurdle
        model = HurdleModel(backbone).to(device)
    elif arch_name == 'option_b': # Rating-MoE
        model = RatingMoEModel(backbone).to(device)
    elif arch_name == 'hybrid_a_to_b': # Hurdle-Gated MoE
        model = HurdleGatedMoE(backbone).to(device)
    else: # hybrid_b_to_a: MoE with Hurdle Arbitrator
        model = MoEHurdleArbitrator(backbone).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)

    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        tot_loss = 0.0
        n_b = 0
        for batch in train_loader:
            h_idx, p, h_asps, hist_f, hist_mask, y_o_cont, y_o_cls, o_mask, is_disaster = [b.to(device) for b in batch]
            preds = model(h_idx, p, h_asps, hist_f, hist_mask, training=True)

            probs = preds['probs_5']
            # Focal ordinal cross-entropy
            log_p = torch.log(probs.gather(1, y_o_cls.unsqueeze(1)).squeeze(1) + 1e-8)
            loss_ce = - (log_p * o_mask).sum() / torch.clamp(o_mask.sum(), min=1.0)

            # L1 auxiliary on expected value
            loss_ev = (torch.abs(preds['pred_ev'] - y_o_cont) * o_mask).sum() / torch.clamp(o_mask.sum(), min=1.0)

            # Extra hurdle BCE loss for hurdle models
            loss_hurdle = 0.0
            if 'hurdle_logit' in preds:
                # Weighted BCE for disaster (1-2 stars)
                bce = F.binary_cross_entropy_with_logits(preds['hurdle_logit'], is_disaster, pos_weight=torch.tensor(3.0, device=device))
                loss_hurdle = 0.5 * bce

            total_loss = loss_ce + 0.5 * loss_ev + loss_hurdle

            optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            tot_loss += total_loss.item()
            n_b += 1

        print(f"Epoch {epoch:02d}/{epochs:02d} | Loss: {tot_loss/n_b:.4f}")

    train_time = time.time() - t0
    print(f"Training completed in {train_time:.2f}s.")

    # Evaluate
    model.eval()
    with torch.no_grad():
        for batch in test_loader:
            h_idx, p, h_asps, hist_f, hist_mask, y_o_cont, y_o_cls, o_mask, is_disaster = [b.to(device) for b in batch]
            preds = model(h_idx, p, h_asps, hist_f, hist_mask, training=False)
            pred_med = preds['pred_med'].cpu().numpy()
            pred_ev = preds['pred_ev'].cpu().numpy()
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
            print(f"  PER-STAR EVALUATION BREAKDOWN: [{arch_name.upper()}]")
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
            print(f"  USER HISTORY BUCKET BREAKDOWN: [{arch_name.upper()}]")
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
                'arch_name': arch_name,
                'overall_med': overall_med_mae,
                'overall_ev': overall_ev_mae,
                'train_time': train_time,
                'star_results': star_results,
                'bucket_results': bucket_results,
                'test_mini': test_mini
            }


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--arch', type=str, default='all', choices=['option_a', 'option_b', 'hybrid_a_to_b', 'hybrid_b_to_a', 'all'])
    parser.add_argument('--epochs', type=int, default=10)
    args = parser.parse_args()

    if args.arch == 'all':
        archs = ['option_a', 'option_b', 'hybrid_a_to_b', 'hybrid_b_to_a']
        all_res = []
        for a in archs:
            res = train_and_eval_architecture(a, epochs=args.epochs)
            all_res.append(res)

        print("\n\n" + "#" * 90)
        print("  FINAL 4-WAY BENCHMARK: OPTION A vs OPTION B vs HYBRID (A->B) vs HYBRID (B->A)")
        print("#" * 90)
        print(f"{'Architecture':<22} | {'1★ MAE':<8} | {'2★ MAE':<8} | {'3★ MAE':<8} | {'4★ MAE':<8} | {'5★ MAE':<8} | {'OVERALL MAE'}")
        print("-" * 90)
        for r in all_res:
            s = r['star_results']
            print(f"{r['arch_name']:<22} | {s[1]['med_mae']:<8.4f} | {s[2]['med_mae']:<8.4f} | {s[3]['med_mae']:<8.4f} | {s[4]['med_mae']:<8.4f} | {s[5]['med_mae']:<8.4f} | {r['overall_med']:.4f}")
        print("#" * 90)
    else:
        train_and_eval_architecture(args.arch, epochs=args.epochs)
