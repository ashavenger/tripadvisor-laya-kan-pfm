import os
import sys
import json
import time
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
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
# 2. STABILIZED M-ConFIG OPTIMIZER (ICLR 2025 CONFLICT-FREE INVERSE GRADIENTS)
# ==============================================================================
class StabilizedMConFIGOptimizer:
    """
    Stabilized Momentum Conflict-Free Inverse Gradients (M-ConFIG).
    Features:
    - Normalizes gradients prior to Gram matrix computation (guarantees diag(K) == 1.0).
    - Filters out inactive / zero-sample tasks dynamically per mini-batch.
    - Uses regularized inverse Gram projection to resolve gradient opposition.
    - Scales consensus vector to average task gradient norm for smooth Adam compatibility.
    """
    def __init__(self, base_optimizer, num_tasks=3, momentum=0.8, reg_lambda=0.05):
        self.optimizer = base_optimizer
        self.num_tasks = num_tasks
        self.momentum = momentum
        self.reg_lambda = reg_lambda
        self.grad_momentum = {}

    def zero_grad(self):
        self.optimizer.zero_grad()

    def step(self, task_losses, params):
        # 1. Compute gradients for each active task
        active_indices = []
        active_grads = []
        task_norms = []

        total_p = sum(p.numel() for p in params if p.requires_grad)

        for i, loss in enumerate(task_losses):
            if loss is not None and loss.requires_grad and loss.item() != 0.0:
                self.optimizer.zero_grad()
                loss.backward(retain_graph=True)
                flat = torch.cat([(p.grad.flatten() if p.grad is not None else torch.zeros(p.numel(), device=p.device)) for p in params if p.requires_grad])
                norm = flat.norm().item()
                if norm > 1e-6:
                    active_indices.append(i)
                    active_grads.append(flat)
                    task_norms.append(norm)

        if len(active_grads) == 0:
            self.optimizer.zero_grad()
            return

        if len(active_grads) == 1:
            # Single task active: standard gradient step
            offset = 0
            self.optimizer.zero_grad()
            for p in params:
                if p.requires_grad:
                    n = p.numel()
                    p.grad = active_grads[0][offset:offset+n].view_as(p).clone()
                    offset += n
            self.optimizer.step()
            return

        # 2. Normalized momentum tracking per task
        m_vecs = []
        for idx, g, norm in zip(active_indices, active_grads, task_norms):
            u = g / (norm + 1e-8)
            if idx not in self.grad_momentum:
                self.grad_momentum[idx] = u.clone()
            else:
                self.grad_momentum[idx] = self.momentum * self.grad_momentum[idx] + (1.0 - self.momentum) * u
            m_norm = self.grad_momentum[idx].norm().item()
            m_vecs.append(self.grad_momentum[idx] / (m_norm + 1e-8))

        M = torch.stack(m_vecs, dim=1) # [P, K_active]
        k_active = len(active_indices)

        # 3. Normalized Gram matrix: diag(K) is strictly 1.0!
        K = torch.matmul(M.t(), M) # [K_active, K_active]
        reg = self.reg_lambda * torch.eye(k_active, device=K.device)

        try:
            alpha = torch.linalg.solve(K + reg, torch.ones(k_active, 1, device=K.device)).squeeze(-1)
        except Exception:
            alpha = torch.ones(k_active, device=K.device) / k_active

        # Projected conflict-free weights onto simplex
        alpha = torch.clamp(alpha, min=0.0)
        sum_alpha = alpha.sum()
        if sum_alpha > 1e-6:
            alpha = alpha / sum_alpha
        else:
            alpha = torch.ones(k_active, device=K.device) / k_active

        # 4. Consensus direction scaled by mean task gradient norm
        consensus_unit = torch.matmul(M, alpha)
        avg_norm = float(np.mean(task_norms))
        g_cf = consensus_unit * avg_norm

        # 5. Assign to parameters and perform AdamW step
        offset = 0
        self.optimizer.zero_grad()
        for p in params:
            if p.requires_grad:
                n = p.numel()
                p.grad = g_cf[offset:offset+n].view_as(p).clone()
                offset += n

        torch.nn.utils.clip_grad_norm_(params, 1.0)
        self.optimizer.step()


# ==============================================================================
# 3. KAN LAYER & PAIRWISE FACTORIZATION MACHINE
# ==============================================================================
class KANLinear(nn.Module):
    """
    Kolmogorov-Arnold Network Layer with learnable Gaussian RBF edge splines.
    """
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
        base_out = nn.functional.linear(self.base_act(x), self.base_weight)
        diff = x.unsqueeze(-1) - self.grid
        basis = torch.exp(-((diff / self.h) ** 2))
        spline_out = torch.einsum('bik,oik->bo', basis, self.spline_weight)
        return base_out + spline_out


class PairwiseFactorizationMachine(nn.Module):
    """
    Pairwise Factorization Machine (PFM) for O(M * D) 2nd-order feature interactions.
    """
    def __init__(self):
        super().__init__()

    def forward(self, field_vectors):
        # field_vectors: [B, num_fields, D]
        sum_vec = torch.sum(field_vectors, dim=1)
        sum_sq = sum_vec ** 2
        sq_vec = field_vectors ** 2
        sq_sum = torch.sum(sq_vec, dim=1)
        return 0.5 * (sum_sq - sq_sum)


# ==============================================================================
# 4. KAN-PFM MODEL WITH MULTI-MODAL TOWERS & ENERGY MATCHING
# ==============================================================================
class InductiveUserTower(nn.Module):
    def __init__(self, num_hotels, hotel_emb_dim=32, text_proj_dim=64, hidden_dim=128, history_dropout=0.5):
        super().__init__()
        self.template_vector = nn.Parameter(torch.randn(hidden_dim) * 0.05)
        in_dim = hotel_emb_dim + text_proj_dim + 7
        self.hist_encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.attn_query = nn.Parameter(torch.randn(hidden_dim) * 0.05)
        self.history_dropout = history_dropout
        self.hidden_dim = hidden_dim

    def forward(self, hist_h_emb, hist_t_emb, hist_residuals, hist_mask, training=True):
        B, max_h, _ = hist_residuals.shape
        hist_feats = torch.cat([hist_h_emb, hist_t_emb, hist_residuals], dim=-1)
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
    def __init__(self, num_hotels, hotel_text_embeddings, emb_dim=32, hidden_dim=128):
        super().__init__()
        self.hotel_emb = nn.Embedding(num_hotels, emb_dim)
        self.hotel_bias = nn.Embedding(num_hotels, 1)
        nn.init.zeros_(self.hotel_bias.weight)
        self.price_proj = nn.Sequential(nn.Linear(1, 16), nn.GELU())
        self.register_buffer('hotel_text_emb', hotel_text_embeddings)
        self.text_proj = nn.Sequential(nn.Linear(384, 64), nn.LayerNorm(64), nn.GELU())
        in_dim = emb_dim + 1 + 16 + 64
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )

    def forward(self, h_idx, price):
        h_e = self.hotel_emb(h_idx)
        h_b = self.hotel_bias(h_idx)
        p_e = self.price_proj(price)
        t_e = self.text_proj(self.hotel_text_emb[h_idx])
        x = torch.cat([h_e, h_b, p_e, t_e], dim=-1)
        return self.encoder(x), h_b, h_e, t_e


class KAN_PFM_EnergyHead(nn.Module):
    def __init__(self, hidden_dim=128, subspace_dim=16, num_aspects=7, num_classes=5, temperature=1.0):
        super().__init__()
        self.num_aspects = num_aspects
        self.num_classes = num_classes
        self.subspace_dim = subspace_dim
        self.temperature = temperature

        self.W_u = nn.Parameter(torch.randn(num_aspects, hidden_dim, subspace_dim) * 0.05)
        self.W_i = nn.Parameter(torch.randn(num_aspects, hidden_dim, subspace_dim) * 0.05)

        self.aspect_classifier = nn.Sequential(
            nn.Linear(subspace_dim, 32),
            nn.GELU(),
            nn.Linear(32, num_classes)
        )

        self.u_proj = nn.Linear(hidden_dim, subspace_dim)
        self.h_proj = nn.Linear(hidden_dim, subspace_dim)
        self.pfm = PairwiseFactorizationMachine()

        kan_in_dim = subspace_dim + num_aspects + 1 # 16 + 7 + 1 = 24
        self.kan1 = KANLinear(kan_in_dim, 32, num_grids=8)
        self.kan_norm = nn.LayerNorm(32)
        self.kan2 = KANLinear(32, num_classes, num_grids=8)

        self.trans_layer = nn.Sequential(
            nn.Linear(kan_in_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 384)
        )

        self.register_buffer('star_values', torch.arange(1.0, 6.0, dtype=torch.float32))

    def forward(self, u_rep, h_rep, h_bias):
        u_k = torch.einsum('bd,kdc->bkc', u_rep, self.W_u)
        i_k = torch.einsum('bd,kdc->bkc', h_rep, self.W_i)
        aspect_features = u_k * i_k

        aspect_logits = self.aspect_classifier(aspect_features)
        aspect_probs = torch.softmax(aspect_logits, dim=-1)
        aspect_ev = torch.sum(aspect_probs * self.star_values.view(1, 1, 5), dim=-1)

        u_field = self.u_proj(u_rep).unsqueeze(1)
        h_field = self.h_proj(h_rep).unsqueeze(1)
        all_fields = torch.cat([u_field, h_field, aspect_features], dim=1)
        pfm_inter = self.pfm(all_fields) # [B, 16]

        kan_in = torch.cat([pfm_inter, aspect_ev, h_bias], dim=-1) # [B, 24]

        # KAN outputs scalar energies E(x, y) for y in {1, 2, 3, 4, 5}
        kan_h = self.kan_norm(self.kan1(kan_in))
        energies = self.kan2(kan_h) # [B, 5]

        # Gibbs distribution: P(y = c | x) = exp(-E(x, c)/T) / sum_k exp(-E(x, k)/T)
        neg_energy = -energies / self.temperature
        probs = torch.softmax(neg_energy, dim=-1)
        overall_ev = torch.sum(probs * self.star_values.view(1, 5), dim=-1)
        overall_median = compute_continuous_median(probs)
        pred_text_emb = self.trans_layer(kan_in)

        return {
            'aspect_logits': aspect_logits,
            'aspect_probs': aspect_probs,
            'aspect_ev': aspect_ev,
            'energies': energies,
            'overall_probs': probs,
            'overall_ev': overall_ev,
            'overall_median': overall_median,
            'pred_text_emb': pred_text_emb
        }

    def compute_energy_matching_loss(self, energies, target_class, overall_mask, gamma=0.3):
        """
        True LeCun Margin-based Energy Matching Loss:
        L = E(x, y*) + T * log sum_y exp( (-E(x, y) + gamma * |y - y*|) / T )
        """
        valid = overall_mask.bool()
        if valid.sum() == 0:
            return torch.tensor(0.0, device=energies.device)

        e_v = energies[valid]
        t_v = target_class[valid]
        B_v = e_v.shape[0]

        target_energy = e_v.gather(1, t_v.unsqueeze(1)).squeeze(1) # [B_v]
        stars = self.star_values.to(energies.device).view(1, 5)
        true_stars = (t_v.float() + 1.0).view(B_v, 1)
        dist_margin = gamma * torch.abs(stars - true_stars)

        free_energy = self.temperature * torch.logsumexp((-e_v + dist_margin) / self.temperature, dim=-1)
        loss_em = (target_energy + free_energy).mean()
        return loss_em

    def compute_per_star_losses(self, energies, target_class, overall_mask, gamma=0.3):
        """
        Decomposes the Energy Matching objective into 5 distinct star tasks (1..5 stars).
        Computes per-star margin-based energy loss for all samples where ground truth is star c.
        """
        valid = overall_mask.bool()
        stars = self.star_values.to(energies.device).view(1, 5)
        star_losses = []

        for c in range(5):
            mask_c = valid & (target_class == c)
            if mask_c.sum() > 0:
                e_c = energies[mask_c]
                t_c = target_class[mask_c]
                B_c = e_c.shape[0]

                target_energy = e_c[:, c]
                true_stars = (t_c.float() + 1.0).view(B_c, 1)
                dist_margin = gamma * torch.abs(stars - true_stars)
                free_energy = self.temperature * torch.logsumexp((-e_c + dist_margin) / self.temperature, dim=-1)
                l_c = (target_energy + free_energy).mean()
            else:
                l_c = None
            star_losses.append(l_c)
        return star_losses


class KAN_PFM_Model(nn.Module):
    def __init__(self, num_hotels, hotel_text_embeddings):
        super().__init__()
        self.hotel_tower = MultimodalHotelTower(num_hotels=num_hotels, hotel_text_embeddings=hotel_text_embeddings)
        self.user_tower = InductiveUserTower(num_hotels=num_hotels, hotel_emb_dim=32, text_proj_dim=64, hidden_dim=128)
        self.head = KAN_PFM_EnergyHead(hidden_dim=128, subspace_dim=16, num_aspects=7, num_classes=5)

    def forward(self, h_idx, price, hist_h_idx, hist_res, hist_mask, training=True):
        h_rep, h_b, _, _ = self.hotel_tower(h_idx, price)
        B, max_h = hist_h_idx.shape
        flat_hist_h = hist_h_idx.view(-1)
        hist_h_emb = self.hotel_tower.hotel_emb(flat_hist_h).view(B, max_h, 32)
        flat_hist_t = self.hotel_tower.hotel_text_emb[flat_hist_h]
        hist_t_emb = self.hotel_tower.text_proj(flat_hist_t).view(B, max_h, 64)
        u_rep = self.user_tower(hist_h_emb, hist_t_emb, hist_res, hist_mask, training=training)
        return self.head(u_rep, h_rep, h_b)


# ==============================================================================
# 5. DATASET & PREPARATION
# ==============================================================================
class TransNetsDataset(Dataset):
    def __init__(self, df, hotel_to_idx, price_mean, price_std, hotel_aspect_means, user_history_dict, target_text_embs=None, max_hist=5):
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
        self.max_hist = max_hist
        self.user_history_dict = user_history_dict
        self.hotel_aspect_means = hotel_aspect_means
        self.hotel_to_idx = hotel_to_idx
        self.target_text_embs = target_text_embs

    def __len__(self):
        return len(self.hotel_indices)

    def __getitem__(self, idx):
        uid = self.user_ids[idx]
        hid = self.hotel_ids[idx]
        past_reviews = self.user_history_dict.get(uid, [])
        valid_past = [r for r in past_reviews if r['hotel_id'] != hid][:self.max_hist]
        hist_h_indices = torch.zeros(self.max_hist, dtype=torch.long)
        hist_residuals = torch.zeros(self.max_hist, 7, dtype=torch.float32)
        hist_mask = torch.zeros(self.max_hist, dtype=torch.float32)
        for i, rev in enumerate(valid_past):
            h_idx = self.hotel_to_idx.get(rev['hotel_id'], 0)
            hist_h_indices[i] = h_idx
            h_mean = self.hotel_aspect_means[h_idx]
            rev_asp = rev['aspects']
            res = np.where(rev_asp != -1.0, rev_asp - h_mean, 0.0)
            hist_residuals[i] = torch.tensor(res, dtype=torch.float32)
            hist_mask[i] = 1.0
        target_text_emb = self.target_text_embs[idx] if self.target_text_embs is not None else torch.zeros(384, dtype=torch.float32)
        has_text = 1.0 if self.target_text_embs is not None else 0.0
        return (
            self.hotel_indices[idx], self.prices[idx], hist_h_indices, hist_residuals, hist_mask,
            target_text_emb, torch.tensor(has_text, dtype=torch.float32),
            self.overall_continuous[idx], self.overall_class[idx], self.overall_mask[idx],
            self.aspect_continuous[idx], self.aspect_class[idx], self.aspect_mask[idx]
        )


# ==============================================================================
# 6. BENCHMARK RUNNER FOR ADAM, M-ConFIG, AND M-ConFIG+ADAM (FOR EACH STAR)
# ==============================================================================
def train_and_eval(mode='adam', epochs=5):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("\n" + "=" * 80)
    print(f"  BENCHMARKING KAN-PFM + ENERGY MATCHING | MODE: [{mode.upper()}] ({epochs} Epochs)")
    print("=" * 80)

    train_df = pd.read_parquet('data/train_temporal.parquet')
    test_df = pd.read_parquet('data/test_temporal.parquet')

    with open('data/hotel_to_idx.json', 'r') as f:
        hotel_to_idx = json.load(f)
    num_hotels = len(hotel_to_idx) + 1
    hotel_text_emb = torch.load('data/hotel_text_embeddings.pt', map_location='cpu', weights_only=True)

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

    # Stratified test set: balanced across stars AND diverse across user buckets
    # 50 samples per star (250 samples)
    test_star_dfs = []
    for star in [1, 2, 3, 4, 5]:
        sub_s = test_df_copy[test_df_copy['overall_rating'] == star]
        test_star_dfs.append(sub_s.sample(min(50, len(sub_s)), random_state=42))
    test_mini = pd.concat(test_star_dfs).sample(frac=1.0, random_state=42).reset_index(drop=True)

    train_mini = train_df.sample(2500, random_state=42).reset_index(drop=True)

    log_prices = np.log(np.maximum(train_df['price'].values, 0) + 1.0)
    p_mean, p_std = float(np.mean(log_prices)), float(np.std(log_prices))

    train_ds = TransNetsDataset(train_mini, hotel_to_idx, p_mean, p_std, hotel_aspect_means, user_history_dict, target_text_embs=None, max_hist=5)
    test_ds = TransNetsDataset(test_mini, hotel_to_idx, p_mean, p_std, hotel_aspect_means, user_history_dict, target_text_embs=None, max_hist=5)

    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=len(test_mini), shuffle=False)

    model = KAN_PFM_Model(num_hotels=num_hotels, hotel_text_embeddings=hotel_text_emb).to(device)
    base_optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)

    if mode == 'mconfig':
        # Coarse multi-objective: EM loss + Aspect CE + EV loss
        opt = StabilizedMConFIGOptimizer(base_optimizer, num_tasks=3, momentum=0.8, reg_lambda=0.05)
    elif mode == 'mconfig_adam_per_star':
        # Fine-grained multi-objective across ALL 5 stars + aspect loss
        opt = StabilizedMConFIGOptimizer(base_optimizer, num_tasks=6, momentum=0.8, reg_lambda=0.05)
    else: # adam
        opt = None

    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        tot_loss = 0.0
        n_b = 0
        for batch in train_loader:
            h_idx, p, hist_h, hist_res, hist_mask, tgt_txt, has_txt, y_o_cont, y_o_cls, o_mask, y_a_cont, y_a_cls, a_mask = [b.to(device) for b in batch]
            preds = model(h_idx, p, hist_h, hist_res, hist_mask, training=True)

            # Aspect loss
            B = preds['aspect_logits'].shape[0]
            asp_logits_flat = preds['aspect_logits'].view(B * 7, 5)
            asp_cls_flat = y_a_cls.view(B * 7)
            mask_flat = a_mask.view(B * 7).bool()
            loss_asp = nn.functional.cross_entropy(asp_logits_flat[mask_flat], asp_cls_flat[mask_flat]) if mask_flat.sum() > 0 else torch.tensor(0.0, device=device)

            if mode == 'mconfig_adam_per_star':
                star_losses = model.head.compute_per_star_losses(preds['energies'], y_o_cls, o_mask, gamma=0.3)
                ev_aux = (torch.abs(preds['overall_ev'] - y_o_cont) * o_mask).sum() / torch.clamp(o_mask.sum(), min=1.0)
                # 5 per-star energy tasks + 1 aspect task
                task_losses = star_losses + [0.5 * loss_asp]
                opt.step(task_losses, list(model.parameters()))
                batch_loss = sum(l.item() for l in star_losses if l is not None) + 0.5 * loss_asp.item()
            elif mode == 'mconfig':
                em_loss = model.head.compute_energy_matching_loss(preds['energies'], y_o_cls, o_mask, gamma=0.3)
                ev_aux = (torch.abs(preds['overall_ev'] - y_o_cont) * o_mask).sum() / torch.clamp(o_mask.sum(), min=1.0)
                opt.step([em_loss, ev_aux, 0.5 * loss_asp], list(model.parameters()))
                batch_loss = em_loss.item() + ev_aux.item() + 0.5 * loss_asp.item()
            else: # mode == 'adam'
                em_loss = model.head.compute_energy_matching_loss(preds['energies'], y_o_cls, o_mask, gamma=0.3)
                ev_aux = (torch.abs(preds['overall_ev'] - y_o_cont) * o_mask).sum() / torch.clamp(o_mask.sum(), min=1.0)
                loss_total = em_loss + 0.5 * ev_aux + 0.5 * loss_asp
                base_optimizer.zero_grad()
                loss_total.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                base_optimizer.step()
                batch_loss = loss_total.item()

            tot_loss += batch_loss
            n_b += 1

        print(f"Epoch {epoch:02d}/{epochs:02d} | Loss: {tot_loss/n_b:.4f}")

    train_time = time.time() - t0
    print(f"Training completed in {train_time:.2f}s.")

    # Detailed Evaluation
    model.eval()
    with torch.no_grad():
        for batch in test_loader:
            h_idx, p, hist_h, hist_res, hist_mask, _, _, y_o_cont, y_o_cls, o_mask, y_a_cont, y_a_cls, a_mask = [b.to(device) for b in batch]
            preds = model(h_idx, p, hist_h, hist_res, hist_mask, training=False)
            pred_med = preds['overall_median'].cpu().numpy()
            pred_ev = preds['overall_ev'].cpu().numpy()
            energies = preds['energies'].cpu().numpy() # [B, 5]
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

            print(f"\n" + "-" * 80)
            print(f"  PER-STAR EVALUATION BREAKDOWN: [{mode.upper()}]")
            print("-" * 80)
            print(f"{'Star':<6} | {'Count':<6} | {'Mean Pred':<10} | {'Med MAE':<10} | {'EV MAE':<10} | {'Acc (±0.5)':<12} | {'Acc (±1.0)':<12}")
            print("-" * 80)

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

            print("-" * 80)
            print(f"  USER HISTORY BUCKET BREAKDOWN: [{mode.upper()}]")
            print("-" * 80)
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
            print("=" * 80)

            # Energy landscape analysis: average energy vector per ground truth star
            energy_table = {}
            for star in [1, 2, 3, 4, 5]:
                idx_star = np.where(true_o == star)[0]
                if len(idx_star) > 0:
                    mean_energies = energies[idx_star].mean(axis=0)
                    energy_table[star] = mean_energies

            return {
                'mode': mode,
                'overall_med': overall_med_mae,
                'overall_ev': overall_ev_mae,
                'train_time': train_time,
                'star_results': star_results,
                'bucket_results': bucket_results,
                'energy_table': energy_table
            }


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, default='all', choices=['adam', 'mconfig', 'mconfig_adam_per_star', 'all'])
    parser.add_argument('--epochs', type=int, default=5)
    args = parser.parse_args()

    if args.mode == 'all':
        modes = ['adam', 'mconfig', 'mconfig_adam_per_star']
        all_res = []
        for m in modes:
            res = train_and_eval(m, epochs=args.epochs)
            all_res.append(res)

        print("\n\n" + "#" * 85)
        print("  FINAL COMPREHENSIVE BENCHMARK: ADAM vs M-ConFIG vs M-ConFIG+ADAM (FOR EACH STAR)")
        print("#" * 85)
        print(f"{'Optimizer Mode':<24} | {'1★ MAE':<8} | {'2★ MAE':<8} | {'3★ MAE':<8} | {'4★ MAE':<8} | {'5★ MAE':<8} | {'OVERALL MAE'}")
        print("-" * 85)
        for r in all_res:
            s = r['star_results']
            print(f"{r['mode']:<24} | {s[1]['med_mae']:<8.4f} | {s[2]['med_mae']:<8.4f} | {s[3]['med_mae']:<8.4f} | {s[4]['med_mae']:<8.4f} | {s[5]['med_mae']:<8.4f} | {r['overall_med']:.4f}")
        print("#" * 85)

        print("\n" + "=" * 85)
        print("  ENERGY LANDSCAPE AUDIT (Mean Energy Predicted E(x, y) for y in 1..5 stars)")
        print("=" * 85)
        for r in all_res:
            print(f"\n--- Model: {r['mode'].upper()} ---")
            print(f"{'True Rating':<12} | {'E(x, 1★)':<10} | {'E(x, 2★)':<10} | {'E(x, 3★)':<10} | {'E(x, 4★)':<10} | {'E(x, 5★)':<10} | {'Min Energy Class'}")
            print("-" * 85)
            for star in [1, 2, 3, 4, 5]:
                e_vec = r['energy_table'][star]
                min_c = np.argmin(e_vec) + 1
                match_str = "MATCH" if min_c == star else f"off by {abs(min_c - star)}"
                print(f"{star}★ reviews   | {e_vec[0]:<10.3f} | {e_vec[1]:<10.3f} | {e_vec[2]:<10.3f} | {e_vec[3]:<10.3f} | {e_vec[4]:<10.3f} | {min_c}★ ({match_str})")
        print("=" * 85)
    else:
        train_and_eval(args.mode, epochs=args.epochs)
