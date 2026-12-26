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
from transformers import AutoTokenizer, AutoModel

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
# 2. M-ConFIG OPTIMIZER (MOMENTUM CONFLICT-FREE INVERSE GRADIENTS)
# ==============================================================================
class MConFIGOptimizer:
    def __init__(self, base_optimizer, num_tasks=3, momentum=0.9):
        self.optimizer = base_optimizer
        self.num_tasks = num_tasks
        self.momentum = momentum
        self.grad_momentum = None

    def zero_grad(self):
        self.optimizer.zero_grad()

    def step(self, task_losses, params):
        # 1. Compute gradients for each task
        task_grads = []
        for loss in task_losses:
            self.optimizer.zero_grad()
            if loss.requires_grad and loss.item() != 0.0:
                loss.backward(retain_graph=True)
                flat = torch.cat([(p.grad.flatten() if p.grad is not None else torch.zeros(p.numel(), device=p.device)) for p in params if p.requires_grad])
            else:
                flat = torch.zeros(sum(p.numel() for p in params if p.requires_grad), device=params[0].device)
            task_grads.append(flat)

        G = torch.stack(task_grads, dim=1) # [P, num_tasks]

        # 2. Update momentum
        if self.grad_momentum is None:
            self.grad_momentum = G.clone()
        else:
            self.grad_momentum = self.momentum * self.grad_momentum + (1.0 - self.momentum) * G

        M = self.grad_momentum

        # 3. Conflict-Free Inverse-Gram Weights
        m = self.num_tasks
        K = torch.matmul(M.t(), M)
        reg = 1e-4 * (torch.trace(K) / m + 1e-6) * torch.eye(m, device=K.device)
        try:
            alpha = torch.linalg.solve(K + reg, torch.ones(m, 1, device=K.device)).squeeze(-1)
        except Exception:
            alpha = torch.ones(m, device=K.device) / m

        alpha = torch.clamp(alpha, min=0.0)
        sum_alpha = alpha.sum()
        if sum_alpha > 1e-8:
            alpha = alpha / sum_alpha
        else:
            alpha = torch.ones(m, device=K.device) / m

        # 4. Projected conflict-free gradient direction
        g_cf = torch.matmul(M, alpha)

        # 5. Assign to parameters and perform AdamW update step
        offset = 0
        self.optimizer.zero_grad()
        for p in params:
            if p.requires_grad:
                n = p.numel()
                p.grad = g_cf[offset:offset+n].view_as(p).clone()
                offset += n

        self.optimizer.step()


# ==============================================================================
# 3. KAN LAYER & PAIRWISE FACTORIZATION MACHINE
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
        base_out = nn.functional.linear(self.base_act(x), self.base_weight)
        diff = x.unsqueeze(-1) - self.grid
        basis = torch.exp(-((diff / self.h) ** 2))
        spline_out = torch.einsum('bik,oik->bo', basis, self.spline_weight)
        return base_out + spline_out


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
# 4. KAN-PFM MODEL WITH ENERGY MATCHING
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

        # Gibbs distribution over stars: P(y = c | x) = exp(-E(x, c)/T) / sum_k exp(-E(x, k)/T)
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
        True LeCun / Lipman Energy-Based Model Loss:
        L = E(x, y*) + T * log sum_y exp( (-E(x, y) + gamma * |y - y*|) / T )
        Pulls true star energy DOWN, pushes incorrect star energies UP with distance margin.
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

        # Free energy with distance margin
        free_energy = self.temperature * torch.logsumexp((-e_v + dist_margin) / self.temperature, dim=-1)
        loss_em = (target_energy + free_energy).mean()
        return loss_em

    def compute_per_star_losses(self, energies, target_class, overall_mask):
        """
        Decomposes the Energy Matching objective into 5 distinct star tasks (1..5 stars).
        Used by M-ConFIG per-star to resolve gradient conflict between rare and common ratings!
        """
        valid = overall_mask.bool()
        star_losses = []
        for c in range(5):
            mask_c = valid & (target_class == c)
            if mask_c.sum() > 0:
                e_c = energies[mask_c]
                target_e = e_c[:, c]
                free_e = self.temperature * torch.logsumexp(-e_c / self.temperature, dim=-1)
                l_c = (target_e + free_e).mean()
            else:
                l_c = torch.tensor(0.0, device=energies.device)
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
# 5. DATASET DEFINITION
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
# 6. BENCHMARK RUNNER FOR ADAM, M-ConFIG, AND M-ConFIG+ADAM (PER-STAR)
# ==============================================================================
def train_and_eval(mode='adam', epochs=5):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("=" * 72)
    print(f"  BENCHMARKING KAN-PFM + ENERGY MATCHING | MODE: [{mode.upper()}] ({epochs} Epochs)")
    print("=" * 72)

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

    test_b0 = test_df_copy[test_df_copy['train_count'] == 0].sample(min(100, len(test_df_copy[test_df_copy['train_count'] == 0])), random_state=42)
    test_b1 = test_df_copy[test_df_copy['train_count'] == 1].sample(min(35, len(test_df_copy[test_df_copy['train_count'] == 1])), random_state=42)
    test_b2 = test_df_copy[(test_df_copy['train_count'] >= 2) & (test_df_copy['train_count'] <= 4)].sample(min(35, len(test_df_copy[(test_df_copy['train_count'] >= 2) & (test_df_copy['train_count'] <= 4)])), random_state=42)
    test_b5 = test_df_copy[test_df_copy['train_count'] >= 5].sample(min(30, len(test_df_copy[test_df_copy['train_count'] >= 5])), random_state=42)
    test_mini = pd.concat([test_b0, test_b1, test_b2, test_b5]).sample(frac=1.0, random_state=42).reset_index(drop=True)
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
        opt = MConFIGOptimizer(base_optimizer, num_tasks=2, momentum=0.9)
    elif mode == 'mconfig_per_star':
        opt = MConFIGOptimizer(base_optimizer, num_tasks=6, momentum=0.9) # 5 stars + 1 aspect task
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

            if mode == 'mconfig_per_star':
                star_losses = model.head.compute_per_star_losses(preds['energies'], y_o_cls, o_mask)
                task_losses = star_losses + [0.5 * loss_asp]
                opt.step(task_losses, list(model.parameters()))
                batch_loss = sum(l.item() for l in star_losses) + 0.5 * loss_asp.item()
            elif mode == 'mconfig':
                em_loss = model.head.compute_energy_matching_loss(preds['energies'], y_o_cls, o_mask, gamma=0.3)
                ev_aux = (torch.abs(preds['overall_ev'] - y_o_cont) * o_mask).sum() / torch.clamp(o_mask.sum(), min=1.0)
                overall_loss = em_loss + ev_aux
                opt.step([overall_loss, 0.5 * loss_asp], list(model.parameters()))
                batch_loss = overall_loss.item() + 0.5 * loss_asp.item()
            else: # mode == 'adam'
                em_loss = model.head.compute_energy_matching_loss(preds['energies'], y_o_cls, o_mask, gamma=0.3)
                ev_aux = (torch.abs(preds['overall_ev'] - y_o_cont) * o_mask).sum() / torch.clamp(o_mask.sum(), min=1.0)
                loss_total = em_loss + ev_aux + 0.5 * loss_asp
                base_optimizer.zero_grad()
                loss_total.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                base_optimizer.step()
                batch_loss = loss_total.item()

            tot_loss += batch_loss
            n_b += 1

        print(f"Epoch {epoch:02d}/{epochs:02d} | Loss: {tot_loss/n_b:.4f}")

    print(f"Training completed in {time.time() - t0:.2f}s.")

    # Evaluate
    model.eval()
    with torch.no_grad():
        for batch in test_loader:
            h_idx, p, hist_h, hist_res, hist_mask, _, _, y_o_cont, y_o_cls, o_mask, y_a_cont, y_a_cls, a_mask = [b.to(device) for b in batch]
            preds = model(h_idx, p, hist_h, hist_res, hist_mask, training=False)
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

            print(f"\n--- EVALUATION RESULTS FOR MODE: [{mode.upper()}] ---")
            for b in ['0', '1', '2-4', '5+']:
                sub = test_mini[test_mini['bucket'] == b]
                print(f"Bucket {b:<5} (N={len(sub):>3}): Median MAE = {sub['err_med'].mean():.4f} | EV MAE = {sub['err_ev'].mean():.4f}")
            print(f"OVERALL TEST MAE: Median = {test_mini['err_med'].mean():.4f} | EV = {test_mini['err_ev'].mean():.4f}")
            print("=" * 72)

            return {
                'mode': mode,
                'overall_med': float(test_mini['err_med'].mean()),
                'overall_ev': float(test_mini['err_ev'].mean()),
                'b0': float(test_mini[test_mini['bucket'] == '0']['err_med'].mean()),
                'b1': float(test_mini[test_mini['bucket'] == '1']['err_med'].mean()),
                'b2': float(test_mini[test_mini['bucket'] == '2-4']['err_med'].mean()),
                'b5': float(test_mini[test_mini['bucket'] == '5+']['err_med'].mean())
            }


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, default='all', choices=['adam', 'mconfig', 'mconfig_per_star', 'all'])
    parser.add_argument('--epochs', type=int, default=5)
    args = parser.parse_args()

    if args.mode == 'all':
        modes = ['adam', 'mconfig_per_star', 'mconfig']
        all_res = []
        for m in modes:
            res = train_and_eval(m, epochs=args.epochs)
            all_res.append(res)

        print("\n" + "#" * 72)
        print("  FINAL COMPARISON: ADAM vs M-ConFIG vs M-ConFIG+ADAM (PER-STAR)")
        print("#" * 72)
        print(f"{'Optimizer Mode':<20} | {'Bucket 0':<10} | {'Bucket 1':<10} | {'Bucket 2-4':<10} | {'Bucket 5+':<10} | {'OVERALL MAE'}")
        print("-" * 72)
        for r in all_res:
            print(f"{r['mode']:<20} | {r['b0']:<10.4f} | {r['b1']:<10.4f} | {r['b2']:<10.4f} | {r['b5']:<10.4f} | {r['overall_med']:.4f}")
        print("#" * 72)
    else:
        train_and_eval(args.mode, epochs=args.epochs)
