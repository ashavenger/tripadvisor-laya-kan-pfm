"""
LAYA (ModernBERT) + KAN + PFM hotel-rating trainer  --  v2 (leak-free, full-text)
================================================================================
What this script actually does (no marketing):
  * Encoder reads the FULL review text (head+tail truncation only if > --max_len
    tokens, dynamic padding per batch). No character cut-off.
  * Tabular side: hotel embedding, hotel mean-rating priors, price/city/time,
    item-item neighbourhood aggregation, user history (past reviews only).
  * Aspect (KAN) branch + pairwise factorization machine across 6 fields.
  * Output: 5-way distribution = hurdle gate (rating<=2 vs >=3) x within-group
    softmax over 5 learned star anchors.
  * Loss: NLL + ranked probability score (both strictly proper) + gate BCE
    + masked aspect CE (aux). No L1 on the expected value.
  * Prediction: discrete median (MAE-optimal for integer stars) and expected
    value (RMSE-optimal). Both reported.
  * Evaluation: model vs simple baselines (global mean/median, hotel mean,
    CF signal alone) on the same test rows, with paired bootstrap CI.
    Val split picks the checkpoint; the test split is touched once at the end.

Leakage controls:
  * Hotel mean / aspect priors for training rows are leave-one-out.
  * User history only contains reviews strictly EARLIER than the target row,
    for train, val and test alike.
================================================================================
"""

import os
import sys
import json
import time
import math
import random
import re
import argparse
from collections import defaultdict

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

ASPECT_COLS = ['value_rating', 'rooms_rating', 'location_rating', 'cleanliness_rating',
               'front_desk_rating', 'service_rating', 'business_rating']
HIST_DIM = 9          # 7 aspect residuals + overall deviation + similarity to target hotel
MAX_HIST = 10
SHRINK_K = 2.0        # Bayesian shrinkage of hotel means toward the global mean
ANON_HANDLES = {'ATripAdvisorMember', 'lass', '', 'None', 'nan'}
MODEL_KEYS = ['input_ids', 'attention_mask', 'h_idx', 'price', 'h_aspects', 'hist_f', 'hist_mask',
              'city_idx', 'price_feats', 'temp_feats', 'cf_sig']


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


# ==============================================================================
# SECTION 1: MODEL
# ==============================================================================
class KANLinear(nn.Module):
    """SiLU base path + Gaussian-RBF spline path. Inputs are rescaled from
    [x_min, x_max] to [-1, 1] so the grid actually covers the data."""

    def __init__(self, in_features, out_features, num_grids=8, x_min=1.0, x_max=5.0):
        super().__init__()
        self.base_weight = nn.Parameter(torch.randn(out_features, in_features) * 0.05)
        self.base_act = nn.SiLU()
        self.spline_weight = nn.Parameter(torch.randn(out_features, in_features, num_grids) * 0.1)
        self.register_buffer('grid', torch.linspace(-1.0, 1.0, num_grids))
        self.h = 2.0 / (num_grids - 1)
        self.x_mid = (x_min + x_max) / 2.0
        self.x_half = (x_max - x_min) / 2.0

    def forward(self, x):
        x = (x - self.x_mid) / self.x_half
        base_out = F.linear(self.base_act(x), self.base_weight)
        basis = torch.exp(-(((x.unsqueeze(-1) - self.grid) / self.h) ** 2))
        spline_out = torch.einsum('bik,oik->bo', basis, self.spline_weight)
        return base_out + spline_out


class PairwiseFactorizationMachine(nn.Module):
    def forward(self, field_vectors):  # [B, F, K]
        sum_sq = torch.sum(field_vectors, dim=1) ** 2
        sq_sum = torch.sum(field_vectors ** 2, dim=1)
        return 0.5 * (sum_sq - sq_sum)


class RatingLifter(nn.Module):
    """Maps a scalar rating (1..5) to a d_out vector via RBF + Fourier features + MLP."""

    def __init__(self, num_rbf=16, num_fourier=8, d_out=64):
        super().__init__()
        self.register_buffer('rbf_centers', torch.linspace(1.0, 5.0, num_rbf))
        self.rbf_sigma = nn.Parameter(torch.tensor(0.4))
        # Frequencies up to 2*pi per star: smooth in r (the old 2^k schedule reached ~100 rad/star)
        freqs = torch.arange(1, num_fourier + 1, dtype=torch.float32) * (math.pi / 4.0)
        self.register_buffer('fourier_freqs', freqs)
        in_dim = num_rbf + 2 * num_fourier + 1
        self.mlp = nn.Sequential(nn.Linear(in_dim, d_out), nn.LayerNorm(d_out), nn.GELU(),
                                 nn.Linear(d_out, d_out))

    def forward(self, r):
        if r.dim() == 1:
            r = r.unsqueeze(-1)
        diff = r - self.rbf_centers.view(1, -1)
        rbf = torch.exp(-0.5 * (diff / torch.clamp(self.rbf_sigma, min=0.05)) ** 2)
        r_f = r * self.fourier_freqs.view(1, -1)
        return self.mlp(torch.cat([r, rbf, torch.sin(r_f), torch.cos(r_f)], dim=-1))


def encoder_hidden_size(enc):
    hs = getattr(getattr(enc, 'config', None), 'hidden_size', None)
    if hs:
        return int(hs)
    dev = next(enc.parameters()).device
    with torch.no_grad():
        ids = torch.ones(1, 4, dtype=torch.long, device=dev)
        out = enc(input_ids=ids, attention_mask=torch.ones_like(ids))
        h = out.last_hidden_state if hasattr(out, 'last_hidden_state') else out[0]
    return int(h.shape[-1])


class LayaKANPFM(nn.Module):
    def __init__(self, encoder, enc_dim, num_hotels, num_cities, topk_indices, topk_weights,
                 hidden_dim=64, k_subspace=16):
        super().__init__()
        self.encoder = encoder
        self.hidden_dim = hidden_dim

        self.bert_proj = nn.Sequential(nn.Linear(enc_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.rating_lifter = RatingLifter(16, 8, hidden_dim)
        self.register_buffer('star_values', torch.tensor([1., 2., 3., 4., 5.]))

        self.hotel_emb = nn.Embedding(num_hotels, 32)
        self.hotel_bias = nn.Embedding(num_hotels, 1)
        nn.init.zeros_(self.hotel_bias.weight)
        self.price_proj = nn.Sequential(nn.Linear(1, 16), nn.GELU())

        self.city_emb = nn.Embedding(num_cities, 16)
        self.price_feat_mlp = nn.Sequential(nn.Linear(2, 16), nn.GELU())
        self.temp_mlp = nn.Sequential(nn.Linear(5, 16), nn.GELU())
        self.persona_mlp = nn.Sequential(nn.Linear(48, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())

        self.register_buffer('topk_indices', topk_indices)
        self.register_buffer('topk_weights', topk_weights)
        self.nbr_proj = nn.Sequential(nn.Linear(32, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(),
                                      nn.Linear(hidden_dim, hidden_dim))

        # Aspect branch: aspect-ID embedding breaks the permutation invariance
        self.aspect_id_emb = nn.Parameter(torch.randn(7, hidden_dim) * 0.02)
        self.aspect_attn = nn.MultiheadAttention(hidden_dim, num_heads=4, batch_first=True)
        self.aspect_norm = nn.LayerNorm(hidden_dim)
        self.aspect_pool = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.hotel_mlp = nn.Sequential(nn.Linear(32 + 1 + 16 + hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim),
                                       nn.GELU(), nn.Linear(hidden_dim, hidden_dim))

        # User history (past reviews only)
        self.user_hist_mlp = nn.Sequential(nn.Linear(HIST_DIM, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(),
                                           nn.Linear(hidden_dim, hidden_dim))
        self.user_query = nn.Parameter(torch.randn(hidden_dim) * 0.05)
        self.cf_signal_proj = nn.Sequential(nn.Linear(3, 16), nn.GELU(), nn.Linear(16, hidden_dim))

        self.kan_aspect = KANLinear(7, k_subspace, num_grids=8, x_min=1.0, x_max=5.0)

        self.u_field = nn.Linear(hidden_dim, k_subspace)
        self.h_field = nn.Linear(hidden_dim, k_subspace)
        self.cf_field = nn.Linear(hidden_dim, k_subspace)
        self.t_field = nn.Linear(hidden_dim, k_subspace)
        self.k_field = nn.Linear(k_subspace, k_subspace)
        self.s_field = nn.Linear(hidden_dim, k_subspace)
        self.pfm = PairwiseFactorizationMachine()

        # pfm(k) + hotel_bias(1) + u + h + text + cf_signal + neighbourhood (5 x hidden)
        fused_dim = k_subspace + 1 + hidden_dim * 5
        self.fusion = nn.Sequential(nn.Linear(fused_dim, 128), nn.LayerNorm(128), nn.GELU(),
                                    nn.Linear(128, hidden_dim), nn.LayerNorm(hidden_dim))
        self.rating_query_proj = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim),
                                               nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
        self.temperature = nn.Parameter(torch.tensor(0.5))

        self.hurdle_gate = nn.Sequential(nn.Linear(hidden_dim, 32), nn.GELU(), nn.Linear(32, 1))
        self.aspect_classifier = nn.Sequential(nn.Linear(hidden_dim, 32), nn.GELU(), nn.Linear(32, 7 * 5))

    def forward(self, input_ids, attention_mask, h_idx, price, h_aspects, hist_f, hist_mask,
                city_idx, price_feats, temp_feats, cf_sig):
        B = h_idx.shape[0]

        # 1. Encoder on the full review (masked mean pooling)
        enc_out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hs = (enc_out.last_hidden_state if hasattr(enc_out, 'last_hidden_state') else enc_out[0]).float()
        m = attention_mask.unsqueeze(-1).float()
        pooled = (hs * m).sum(1) / m.sum(1).clamp_min(1e-9)
        text_rep = self.bert_proj(pooled)

        # 2. Aspect branch
        asp_lifted = self.rating_lifter(h_aspects.reshape(-1, 1)).view(B, 7, self.hidden_dim)
        asp_lifted = asp_lifted + self.aspect_id_emb.unsqueeze(0)
        asp_attn, _ = self.aspect_attn(asp_lifted, asp_lifted, asp_lifted)
        asp_pooled = self.aspect_pool(self.aspect_norm(asp_lifted + asp_attn).mean(1))

        # 3. Hotel tower
        h_e = self.hotel_emb(h_idx)
        h_b = self.hotel_bias(h_idx)
        h_rep = self.hotel_mlp(torch.cat([h_e, h_b, self.price_proj(price), asp_pooled], dim=-1))

        # 4. Item-item neighbourhood (weighted sum of neighbour embeddings)
        nbr_e = self.hotel_emb(self.topk_indices[h_idx])
        nbr_rep = self.nbr_proj(torch.sum(nbr_e * self.topk_weights[h_idx].unsqueeze(-1), dim=1))

        # 5. Persona + user history
        persona = self.persona_mlp(torch.cat([self.city_emb(city_idx), self.price_feat_mlp(price_feats),
                                              self.temp_mlp(temp_feats)], dim=-1))
        hist_reps = self.user_hist_mlp(hist_f)
        scores = torch.einsum('bmd,d->bm', hist_reps, self.user_query) / (self.hidden_dim ** 0.5)
        scores = scores.masked_fill(hist_mask == 0.0, -1e9)
        attn_w = torch.softmax(scores.float(), dim=-1).to(hist_reps.dtype)
        has_hist = (hist_mask.sum(-1, keepdim=True) > 0).float()
        agg_hist = torch.einsum('bm,bmd->bd', attn_w, hist_reps) * has_hist
        if self.training:  # simulate cold-start users
            agg_hist = agg_hist * (torch.rand(B, 1, device=agg_hist.device) > 0.5).float()
        u_rep = persona + agg_hist

        cf_s_rep = self.cf_signal_proj(cf_sig)
        k_rep = self.kan_aspect(h_aspects)

        # 6. PFM over 6 fields
        fields = torch.stack([self.u_field(u_rep), self.h_field(h_rep), self.cf_field(nbr_rep),
                              self.t_field(text_rep), self.k_field(k_rep), self.s_field(cf_s_rep)], dim=1)
        pfm_out = self.pfm(fields)

        # 7. Fusion
        fused = self.fusion(torch.cat([pfm_out, h_b, u_rep, h_rep, text_rep, cf_s_rep, nbr_rep], dim=-1))

        # 8. Hurdle mixture over star anchors
        z_raw = self.rating_query_proj(fused)
        anchors_raw = self.rating_lifter(self.star_values)
        hurdle_raw = self.hurdle_gate(fused).squeeze(-1)
        with torch.autocast(device_type='cuda', enabled=False):   # keep the distribution math in fp32
            z = F.normalize(z_raw.float(), dim=-1)
            anchors = F.normalize(anchors_raw.float(), dim=-1)
            logits = (z @ anchors.t()) / torch.clamp(self.temperature, min=0.05)
            hurdle_logit = hurdle_raw.float()
            p_low = torch.sigmoid(hurdle_logit).unsqueeze(-1)
            probs = torch.cat([p_low * torch.softmax(logits[:, :2], -1),
                               (1.0 - p_low) * torch.softmax(logits[:, 2:], -1)], dim=-1)

        return {
            'probs_5': probs,
            'pred_ev': (probs * self.star_values).sum(-1),
            'hurdle_logit': hurdle_logit,
            'aspect_logits': self.aspect_classifier(fused).view(B, 7, 5),
        }


# ==============================================================================
# SECTION 2: LEAK-FREE FEATURE CONTEXT
# ==============================================================================
def parse_dates(s):
    d = pd.to_datetime(s, format='%m/%d/%Y', errors='coerce')
    if d.isna().mean() > 0.5:
        d = pd.to_datetime(s, errors='coerce')
    return d


def to_days(s):
    d = parse_dates(s)
    days = (d - pd.Timestamp('1970-01-01')).dt.days.astype('float64')
    fill = float(days.median()) if days.notna().any() else 0.0
    return days.fillna(fill).to_numpy()


def clean_text(t):
    return re.sub(r'\s+', ' ', str(t)).strip()


class FeatureContext:
    """Built once from the (cleaned) TRAIN pool. `build(df, in_pool)` produces features:
       in_pool=True  -> rows whose own label is inside the pool stats: leave-one-out.
       in_pool=False -> external rows (test): full-pool stats.
       In both cases, user history only contains reviews dated strictly before the row."""

    def __init__(self, pool_df, hotel_to_idx, num_hotels, sim_matrix):
        self.hotel_to_idx = hotel_to_idx
        self.num_hotels = num_hotels
        self.sim = sim_matrix
        K = SHRINK_K

        h = self.hotel_index(pool_df)
        y = pool_df['overall_rating'].to_numpy(np.float64)
        asp = pool_df[ASPECT_COLS].to_numpy(np.float64)
        valid = asp > 0

        self.cnt = np.bincount(h, minlength=num_hotels).astype(np.float64)
        self.ysum = np.bincount(h, weights=y, minlength=num_hotels)
        self.asum = np.zeros((num_hotels, 7))
        self.acnt = np.zeros((num_hotels, 7))
        for j in range(7):
            self.asum[:, j] = np.bincount(h, weights=np.where(valid[:, j], asp[:, j], 0.0), minlength=num_hotels)
            self.acnt[:, j] = np.bincount(h, weights=valid[:, j].astype(np.float64), minlength=num_hotels)
        self.gmu = float(y.mean())
        self.gmedian = float(np.median(y))
        tot = self.acnt.sum(0)
        self.gasp = np.where(tot > 0, self.asum.sum(0) / np.maximum(tot, 1.0), 3.5)
        self.mu_full = (self.ysum + K * self.gmu) / (self.cnt + K)
        self.asp_full = (self.asum + K * self.gasp) / (self.acnt + K)

        cities = pool_df['location'].dropna().unique().tolist()
        self.city_to_idx = {c: i + 1 for i, c in enumerate(cities)}
        self.num_cities = len(self.city_to_idx) + 1
        price = pd.to_numeric(pool_df['price'], errors='coerce')
        self.price_fill = float(price.median()) if price.notna().any() else 150.0
        price = price.fillna(self.price_fill).clip(lower=0)
        lp = np.log(price.to_numpy() + 1.0)
        self.price_mean, self.price_std = float(lp.mean()), float(lp.std())
        self.city_median = pool_df.assign(_p=price).groupby('location')['_p'].median().to_dict()

        # per-user history sorted by date
        days = to_days(pool_df['date'])
        uid = pool_df['user_id'].astype(str).to_numpy()
        per_user = defaultdict(list)
        for i in np.argsort(days, kind='stable'):
            if uid[i] not in ANON_HANDLES:
                per_user[uid[i]].append(i)
        self.users = {}
        for u, ids in per_user.items():
            ids = np.asarray(ids)
            self.users[u] = (h[ids], days[ids], y[ids], asp[ids])

    def hotel_index(self, df):
        return df['hotel_id'].astype(str).map(self.hotel_to_idx).fillna(0).astype(int).to_numpy()

    def sim_to(self, a, hj):
        if a <= 0:
            return np.zeros(len(hj))
        return self.sim[a - 1, np.maximum(hj - 1, 0)].astype(np.float64) * (hj > 0)

    def build(self, df, in_pool):
        K = SHRINK_K
        N = len(df)
        h = self.hotel_index(df)
        y = df['overall_rating'].to_numpy(np.float64)
        asp = df[ASPECT_COLS].to_numpy(np.float64)
        valid = asp > 0
        own = 1.0 if in_pool else 0.0

        # hotel priors (leave-one-out for in-pool rows)
        mu = (self.ysum[h] - own * y + K * self.gmu) / (self.cnt[h] - own + K)
        prior = (self.asum[h] - own * np.where(valid, asp, 0.0) + K * self.gasp) / \
                (self.acnt[h] - own * valid + K)

        price = pd.to_numeric(df['price'], errors='coerce').fillna(self.price_fill).clip(lower=0).to_numpy()
        price_norm = (np.log(price + 1.0) - self.price_mean) / (self.price_std + 1e-8)
        locs = df['location'].tolist()
        med = np.array([self.city_median.get(l, 150.0) for l in locs])
        p_val = np.maximum(price, 1.0)
        price_feats = np.stack([np.log(p_val / np.maximum(med, 10.0)), np.log(p_val + 1.0)], axis=1)
        city_idx = np.array([self.city_to_idx.get(l, 0) for l in locs])

        dates = parse_dates(df['date'])
        months = dates.dt.month.fillna(6).to_numpy()
        doy = dates.dt.dayofyear.fillna(180).to_numpy()
        years = dates.dt.year.fillna(2005).to_numpy()
        temporal = np.stack([np.sin(2 * np.pi * months / 12), np.cos(2 * np.pi * months / 12),
                             np.sin(2 * np.pi * doy / 365), np.cos(2 * np.pi * doy / 365),
                             (years - 2001.0) / 8.0], axis=1)

        # user history: strictly earlier reviews of other hotels
        cur_days = to_days(df['date'])
        uids = df['user_id'].astype(str).to_numpy()
        hist = np.zeros((N, MAX_HIST, HIST_DIM), np.float32)
        hmask = np.zeros((N, MAX_HIST), np.float32)
        cf = np.zeros((N, 3), np.float32)
        cf[:, 0] = np.clip(mu, 1.0, 5.0)
        for i in range(N):
            rec = self.users.get(uids[i])
            if rec is None:
                continue
            hh, dd, yy, aa = rec
            sel = np.nonzero((dd < cur_days[i]) & (hh != h[i]))[0][-MAX_HIST:]
            if len(sel) == 0:
                continue
            hj = hh[sel]
            sims = self.sim_to(h[i], hj)
            devs = yy[sel] - self.mu_full[hj]
            res = np.where(aa[sel] > 0, aa[sel] - self.asp_full[hj], 0.0)
            m = len(sel)
            hist[i, :m, :7] = res
            hist[i, :m, 7] = devs
            hist[i, :m, 8] = sims
            hmask[i, :m] = 1.0
            ssum = np.abs(sims).sum()
            pred = mu[i] + ((sims * devs).sum() / ssum if ssum > 1e-4 else 0.0)
            cf[i] = [np.clip(pred, 1.0, 5.0), sims.max(), sims.mean()]

        return {
            'h_idx': h, 'price_norm': price_norm, 'aspect_prior': prior, 'city_idx': city_idx,
            'price_feats': price_feats, 'temporal': temporal, 'hist': hist, 'hist_mask': hmask,
            'cf': cf, 'hotel_mu': mu,
        }


def _tt(x):
    return torch.from_numpy(np.array(x))   # np.array copies -> writable, no PyTorch warning


class ReviewDataset(Dataset):
    def __init__(self, df, ctx, tokenizer, in_pool, max_len=512):
        df = df.reset_index(drop=True)
        f = ctx.build(df, in_pool)
        y = df['overall_rating'].to_numpy(np.float64)
        asp = df[ASPECT_COLS].to_numpy(np.float64)
        valid = asp > 0

        self.t = {
            'h_idx': _tt(f['h_idx']).long(),
            'price': _tt(f['price_norm']).float().unsqueeze(-1),
            'h_aspects': _tt(f['aspect_prior']).float(),
            'hist_f': _tt(f['hist']),
            'hist_mask': _tt(f['hist_mask']),
            'city_idx': _tt(f['city_idx']).long(),
            'price_feats': _tt(f['price_feats']).float(),
            'temp_feats': _tt(f['temporal']).float(),
            'cf_sig': _tt(f['cf']),
            'y_cont': _tt(y).float(),
            'y_cls': _tt(np.clip(np.rint(y) - 1, 0, 4)).long(),
            'y_dis': _tt((y <= 2.0).astype(np.float32)),
            'asp_cls': _tt(np.clip(np.where(valid, np.rint(asp) - 1, 0), 0, 4)).long(),
            'asp_mask': _tt(valid.astype(np.float32)),
        }
        self.hotel_mu = f['hotel_mu']          # for baselines only (not a model input)
        self.cf_pred = f['cf'][:, 0].copy()    # for baselines only
        self.texts = [clean_text(t) for t in df['review_text'].fillna('')]
        self.max_len = max_len
        self.ids = self._tokenize_all(tokenizer)
        self.lengths = np.array([len(x) for x in self.ids])

    def _tokenize_all(self, tokenizer, chunk=1000):
        """Tokenize every review ONCE up front (full text; head+tail only if > max_len)."""
        out = []
        tail = self.max_len // 4
        for i in range(0, len(self.texts), chunk):
            part = self.texts[i:i + chunk]
            try:
                enc = tokenizer(part, truncation=False)['input_ids']
            except Exception:
                enc = [tokenizer(t, truncation=False)['input_ids'] for t in part]
            for ids in enc:
                if len(ids) > self.max_len:               # keep head + tail (incl. final special token)
                    ids = ids[:self.max_len - tail] + ids[-tail:]
                out.append(np.asarray(ids, dtype=np.int32))
        return out

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        item = {'input_ids': torch.from_numpy(self.ids[idx].astype(np.int64))}
        for k, v in self.t.items():
            item[k] = v[idx]
        return item


class LengthBucketBatchSampler(torch.utils.data.Sampler):
    """Shuffles, then sorts by token length inside big chunks so each batch has similar lengths
    (much less padding => faster). Batches themselves are shuffled each epoch."""

    def __init__(self, lengths, batch_size, chunk_mult=50, seed=0):
        self.lengths, self.bs, self.chunk, self.seed, self.epoch = np.asarray(lengths), batch_size, batch_size * chunk_mult, seed, 0

    def __len__(self):
        return math.ceil(len(self.lengths) / self.bs)

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        idx = rng.permutation(len(self.lengths))
        batches = []
        for i in range(0, len(idx), self.chunk):
            c = idx[i:i + self.chunk]
            c = c[np.argsort(self.lengths[c], kind='stable')]
            batches += [c[j:j + self.bs].tolist() for j in range(0, len(c), self.bs)]
        rng.shuffle(batches)
        yield from batches


class Collate:
    """Picklable collate callable (a nested function breaks with spawn/forkserver workers, the default on Python 3.14)."""

    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, items):
        B = len(items)
        L = max(len(it['input_ids']) for it in items)
        L = ((L + 7) // 8) * 8
        ids = torch.full((B, L), self.pad_id, dtype=torch.long)
        mask = torch.zeros((B, L), dtype=torch.long)
        for i, it in enumerate(items):
            n = len(it['input_ids'])
            ids[i, :n] = it['input_ids']
            mask[i, :n] = 1
        out = {'input_ids': ids, 'attention_mask': mask}
        for k in items[0]:
            if k != 'input_ids':
                out[k] = torch.stack([it[k] for it in items])
        return out


def report_token_lengths(tokenizer, texts, max_len, n=2000):
    sample = random.Random(0).sample(list(texts), min(n, len(texts)))
    lens = np.array([len(tokenizer(clean_text(t), truncation=False)['input_ids']) for t in sample])
    print(f"Token lengths (n={len(lens)}): mean={lens.mean():.0f} median={np.median(lens):.0f} "
          f"p95={np.percentile(lens, 95):.0f} max={lens.max()} | truncated at {max_len}: "
          f"{(lens > max_len).mean() * 100:.1f}%", flush=True)


# ==============================================================================
# SECTION 3: LOSSES, PREDICTION, METRICS
# ==============================================================================
def compute_losses(out, batch):
    probs = out['probs_5'].float().clamp_min(1e-7)
    y_cls = batch['y_cls']
    nll = F.nll_loss(probs.log(), y_cls)
    k = torch.arange(4, device=probs.device).unsqueeze(0)
    cdf_true = (k >= y_cls.unsqueeze(1)).float()
    rps = ((probs.cumsum(-1)[:, :4] - cdf_true) ** 2).sum(-1).mean() / 4.0
    gate = F.binary_cross_entropy_with_logits(out['hurdle_logit'].float(), batch['y_dis'])
    ce = F.cross_entropy(out['aspect_logits'].float().view(-1, 5), batch['asp_cls'].view(-1), reduction='none')
    asp = (ce * batch['asp_mask'].view(-1)).sum() / batch['asp_mask'].sum().clamp_min(1.0)
    total = nll + rps + 0.5 * gate + 0.3 * asp
    return {'total': total, 'nll': nll.detach(), 'rps': rps.detach(), 'gate': gate.detach(), 'asp': asp.detach()}


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    P, Y = [], []
    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
            out = model(**{k: batch[k] for k in MODEL_KEYS})
        P.append(out['probs_5'].float().cpu())
        Y.append(batch['y_cont'].cpu())
    return torch.cat(P).numpy(), torch.cat(Y).numpy()


def median_pred(probs):
    return (np.cumsum(probs, axis=1) >= 0.5).argmax(axis=1) + 1.0


def ev_pred(probs):
    return probs @ np.arange(1.0, 6.0)


def nll_of(probs, y):
    cls = np.clip(np.rint(y) - 1, 0, 4).astype(int)
    return float(-np.log(np.clip(probs[np.arange(len(y)), cls], 1e-7, 1.0)).mean())


def summarize(pred, y):
    err = np.abs(pred - y)
    return {'MAE': float(err.mean()), 'RMSE': float(np.sqrt((err ** 2).mean())),
            'acc_round': float((np.rint(pred) == np.rint(y)).mean() * 100.0),
            'within_1': float((err <= 1.0).mean() * 100.0)}


def paired_bootstrap(err_a, err_b, n_boot=1000, seed=0):
    """mean(err_a - err_b) with 95% CI. Negative => A better than B."""
    rng = np.random.default_rng(seed)
    d = err_a - err_b
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


# ==============================================================================
# SECTION 4: DATA LOADING HELPERS
# ==============================================================================
def load_split(path, name):
    df = pd.read_parquet(path)
    text = df['review_text'].fillna('').astype(str)
    ok = (df['overall_rating'] >= 1.0) & ~text.str.contains('showReview', regex=False)
    print(f"{name}: {len(df):,} rows -> {int(ok.sum()):,} after dropping bad ratings / scraped JS artifacts", flush=True)
    return df[ok].reset_index(drop=True)


def load_hotel_index(path):
    with open(path, 'r') as f:
        raw = json.load(f)
    vals = list(raw.values())
    assert len(set(vals)) == len(vals) and max(vals) - min(vals) + 1 == len(vals), \
        "hotel_to_idx must be a contiguous, unique index range"
    shift = 1 - min(vals)
    if shift != 0:
        print(f"hotel_to_idx was {min(vals)}-based; shifting by {shift} so 0 is reserved for unknown hotels")
    return {str(k): int(v) + shift for k, v in raw.items()}


def parse_args():
    p = argparse.ArgumentParser(description="Laya + KAN + PFM hotel rating trainer (v2)")
    p.add_argument('--backbone', default='laya', help="'laya' or a HF id, e.g. answerdotai/ModernBERT-large (A/B test)")
    p.add_argument('--train_samples', type=int, default=30000)
    p.add_argument('--val_samples', type=int, default=3000)
    p.add_argument('--test_samples', type=int, default=5000)
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--max_minutes', type=float, default=0.0, help='stop training after N minutes (0 = off); best-so-far is still evaluated and saved')
    p.add_argument('--run_name', default='default', help='outputs go to runs/<run_name>/ so parallel runs never overwrite each other')
    p.add_argument('--val_source', default='file', choices=['file', 'split'], help="'file' = val_temporal.parquet if present (default), 'split' = random hold-out from train")
    p.add_argument('--log_every', type=int, default=25, help='print progress/ETA every N steps')
    p.add_argument('--max_len', type=int, default=512, help='max tokens fed to the encoder (head+tail if longer)')
    p.add_argument('--min_chars', type=int, default=100, help='min review length for TRAIN/VAL/TEST rows')
    p.add_argument('--lr_bert', type=float, default=2e-5)
    p.add_argument('--lr_head', type=float, default=1e-3)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--no_grad_ckpt', action='store_true', help='disable gradient checkpointing (needs lots of VRAM at 512 tokens)')
    p.add_argument('--topk_base', default='auto', choices=['auto', '0', '1'],
                   help='index base of values stored in topk_indices (auto-detected)')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--data_dir', default='auto', help="folder with the parquet/.pt/.json files ('auto' = ./data if it exists, else .)")
    p.add_argument('--force_png', action='store_true', help='save the results PNG even if the model does not beat the baselines')
    return p.parse_args()


# ==============================================================================
# SECTION 5: MAIN
# ==============================================================================
REQUIRED_FILES = ['train_temporal.parquet', 'test_temporal.parquet', 'hotel_to_idx.json',
                  'inhsm_similarity_matrix.pt', 'inhsm_neighborhood_graph.pt']


def resolve_data_dir(arg):
    d = ('data' if os.path.isdir('data') else '.') if arg == 'auto' else arg
    missing = [f for f in REQUIRED_FILES if not os.path.exists(os.path.join(d, f))]
    if missing:
        raise SystemExit(f"Missing in '{d}': {missing}\n"
                         "Fix the folder (--data_dir) or add the files BEFORE running; nothing was loaded or trained. "
                         "hotel_to_idx.json must be the same mapping the similarity matrix/graph were built with.")
    return d


def save_results_png(path, preds, results, ty, ci_lines, n_test):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = list(preds.keys())
    maes = [results[n]['MAE'] for n in names]
    rmses = [results[n]['RMSE'] for n in names]
    fig, ax = plt.subplots(1, 2, figsize=(16, 6))
    x = np.arange(len(names))
    ax[0].bar(x - 0.2, maes, 0.4, label='MAE')
    ax[0].bar(x + 0.2, rmses, 0.4, label='RMSE')
    ax[0].set_xticks(x)
    ax[0].set_xticklabels([n.replace('Baseline: ', 'B: ').replace('Model ', 'M ') for n in names], rotation=30, ha='right')
    ax[0].set_ylabel('stars')
    ax[0].set_title(f'Test error, same {n_test:,} rows for every method')
    ax[0].legend()
    for i, v in enumerate(maes):
        ax[0].text(i - 0.2, v, f'{v:.3f}', ha='center', va='bottom', fontsize=8)
    err_m = np.abs(preds['Model (discrete median)'] - ty)
    err_h = np.abs(preds['Baseline: hotel mean'] - ty)
    stars = [s for s in range(1, 6) if (np.rint(ty) == s).any()]
    mm = [err_m[np.rint(ty) == s].mean() for s in stars]
    hh = [err_h[np.rint(ty) == s].mean() for s in stars]
    xs = np.arange(len(stars))
    ax[1].bar(xs - 0.2, mm, 0.4, label='Model (median)')
    ax[1].bar(xs + 0.2, hh, 0.4, label='Hotel mean')
    ax[1].set_xticks(xs)
    ax[1].set_xticklabels([f'{s}*' for s in stars])
    ax[1].set_title('MAE by true star rating')
    ax[1].legend()
    fig.suptitle('Laya + KAN + PFM  |  ' + '  |  '.join(ci_lines), fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    args = parse_args()
    data_dir = resolve_data_dir(args.data_dir)   # fail fast, before any GPU time is spent
    print(f"Data dir: {data_dir}", flush=True)
    seed_everything(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("=" * 95)
    print(f"  Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}) | "
          f"backbone={args.backbone} | bs={args.batch_size} | max_len={args.max_len}")
    print("=" * 95, flush=True)

    # ---- backbone
    if args.backbone == 'laya':
        import laya
        agent = laya.Agent()
        tokenizer, encoder = agent.tok, agent.model.encoder
    else:
        from transformers import AutoTokenizer, AutoModel
        tokenizer = AutoTokenizer.from_pretrained(args.backbone)
        encoder = AutoModel.from_pretrained(args.backbone)
    pad_id = getattr(tokenizer, 'pad_token_id', None)
    pad_id = 0 if pad_id is None else int(pad_id)
    enc_dim = encoder_hidden_size(encoder)
    print(f"Encoder hidden size: {enc_dim}", flush=True)
    if not args.no_grad_ckpt and hasattr(encoder, 'gradient_checkpointing_enable'):
        encoder.gradient_checkpointing_enable()

    # ---- data
    train_pool = load_split(os.path.join(data_dir, 'train_temporal.parquet'), 'train')
    test_pool = load_split(os.path.join(data_dir, 'test_temporal.parquet'), 'test')

    hotel_to_idx = load_hotel_index(os.path.join(data_dir, 'hotel_to_idx.json'))
    n_h = len(hotel_to_idx)
    num_hotels = n_h + 1
    sim = torch.load(os.path.join(data_dir, 'inhsm_similarity_matrix.pt'), map_location='cpu', weights_only=True).numpy()
    graph = torch.load(os.path.join(data_dir, 'inhsm_neighborhood_graph.pt'), map_location='cpu', weights_only=True)
    topk_idx, topk_w = graph['topk_indices'].long(), graph['topk_weights'].float()
    assert sim.shape == (n_h, n_h), f"similarity matrix {sim.shape} != ({n_h},{n_h})"
    assert topk_idx.shape[0] == n_h, f"topk rows {topk_idx.shape[0]} != {n_h} hotels"

    lo, hi = int(topk_idx.min()), int(topk_idx.max())
    if args.topk_base == 'auto':
        if lo == 0:
            base = 0
        elif hi == n_h:
            base = 1
        else:
            base = 0
            print(f"WARNING: topk index base ambiguous (min={lo}, max={hi}); assuming 0-based. Use --topk_base to override.")
    else:
        base = int(args.topk_base)
    print(f"topk_indices treated as {base}-based", flush=True)
    topk_idx_p = torch.zeros((num_hotels, topk_idx.shape[1]), dtype=torch.long)
    topk_w_p = torch.zeros((num_hotels, topk_idx.shape[1]), dtype=torch.float32)
    topk_idx_p[1:] = topk_idx + (1 if base == 0 else 0)
    topk_w_p[1:] = topk_w

    ctx = FeatureContext(train_pool, hotel_to_idx, num_hotels, sim)

    def trainable(df):
        return df[df['review_text'].fillna('').astype(str).str.len() >= args.min_chars]

    tr_all = trainable(train_pool)
    val_path = os.path.join(data_dir, 'val_temporal.parquet')
    if args.val_source == 'file' and os.path.exists(val_path):
        # temporal val file = same kind of split as test: external rows, history/stats from the train pool only
        val_all = trainable(load_split(val_path, 'val'))
        val_df = val_all.sample(n=min(args.val_samples, len(val_all)), random_state=args.seed)
        train_df = tr_all.sample(n=min(args.train_samples, len(tr_all)), random_state=args.seed)
        val_in_pool = False
        print("Validation: val_temporal.parquet (temporal, external rows)", flush=True)
    else:
        sub = tr_all.sample(n=min(args.train_samples + args.val_samples, len(tr_all)), random_state=args.seed)
        n_val = min(args.val_samples, len(sub) // 10)
        val_df, train_df = sub.iloc[:n_val], sub.iloc[n_val:]
        val_in_pool = True
        print("Validation: random hold-out from train (optimistic vs the temporal test)", flush=True)
    te_all = trainable(test_pool)
    test_df = te_all.sample(n=min(args.test_samples, len(te_all)), random_state=args.seed)
    print(f"Rows used: train={len(train_df):,} val={len(val_df):,} test={len(test_df):,}", flush=True)
    report_token_lengths(tokenizer, train_df['review_text'].fillna('').astype(str).tolist(), args.max_len)

    print("Building leak-free features (LOO hotel stats, past-only user history)...", flush=True)
    train_ds = ReviewDataset(train_df, ctx, tokenizer, in_pool=True, max_len=args.max_len)
    val_ds = ReviewDataset(val_df, ctx, tokenizer, in_pool=val_in_pool, max_len=args.max_len)
    test_ds = ReviewDataset(test_df, ctx, tokenizer, in_pool=False, max_len=args.max_len)

    collate = Collate(pad_id)
    kw = dict(num_workers=args.num_workers, pin_memory=(device.type == 'cuda'), collate_fn=collate,
              persistent_workers=args.num_workers > 0)
    if args.num_workers > 0 and sys.platform.startswith('linux'):
        kw['multiprocessing_context'] = 'fork'   # Python 3.14 defaults to forkserver, which must pickle the dataset/tokenizer
    train_sampler = LengthBucketBatchSampler(train_ds.lengths, args.batch_size, seed=args.seed)
    train_loader = DataLoader(train_ds, batch_sampler=train_sampler, **kw)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False, **kw)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size * 2, shuffle=False, **kw)

    # ---- model / optimiser
    model = LayaKANPFM(encoder, enc_dim, num_hotels, ctx.num_cities, topk_idx_p, topk_w_p).to(device)
    bert_params = [p for p in model.encoder.parameters() if p.requires_grad]
    head_params = [p for n, p in model.named_parameters() if not n.startswith('encoder.') and p.requires_grad]
    print(f"Params: encoder={sum(p.numel() for p in bert_params) / 1e6:.0f}M head={sum(p.numel() for p in head_params) / 1e6:.2f}M")
    optimizer = torch.optim.AdamW([
        {'params': bert_params, 'lr': args.lr_bert, 'weight_decay': 0.01},
        {'params': head_params, 'lr': args.lr_head, 'weight_decay': 1e-4},
    ])
    total_steps = args.epochs * len(train_loader)
    warm = max(1, int(0.05 * total_steps))

    def lr_lambda(s):
        if s < warm:
            return (s + 1) / warm
        prog = (s - warm) / max(1, total_steps - warm)
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * prog))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # ---- train
    run_dir = os.path.join('runs', args.run_name)
    ckpt_dir, res_dir = os.path.join(run_dir, 'checkpoints'), os.path.join(run_dir, 'results')
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)
    best_path, best_val = os.path.join(ckpt_dir, 'best_val.pt'), float('inf')
    print(f"Outputs -> {run_dir}/", flush=True)
    history, stop = [], False
    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        agg, nb, t0 = defaultdict(float), 0, time.time()
        for batch in train_loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                out = model(**{k: batch[k] for k in MODEL_KEYS})
            losses = compute_losses(out, batch)
            losses['total'].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            for k, v in losses.items():
                agg[k] += float(v.detach())
            nb += 1
            if nb % args.log_every == 0 or nb == len(train_loader):
                el = time.time() - t0
                rate = nb * args.batch_size / max(el, 1e-6)
                eta = (len(train_loader) - nb) * el / nb
                print(f"  ep {epoch} step {nb}/{len(train_loader)} | loss {agg['total'] / nb:.4f} | "
                      f"{rate:.1f} rev/s | epoch ETA {eta / 60:.1f} min", flush=True)
            if args.max_minutes > 0 and (time.time() - t_start) / 60.0 > args.max_minutes:
                print(f"  time budget of {args.max_minutes} min reached -> stopping training early", flush=True)
                stop = True
                break
        vp, vy = predict(model, val_loader, device)
        v_nll = nll_of(vp, vy)
        v_mae_med = summarize(median_pred(vp), vy)['MAE']
        v_mae_ev = summarize(ev_pred(vp), vy)['MAE']
        ep_t = time.time() - t0
        print(f"Epoch {epoch:02d}/{args.epochs} | loss {agg['total'] / nb:.4f} (nll {agg['nll'] / nb:.3f} rps {agg['rps'] / nb:.3f} "
              f"gate {agg['gate'] / nb:.3f} asp {agg['asp'] / nb:.3f}) | VAL nll {v_nll:.4f} MAE(med) {v_mae_med:.4f} "
              f"MAE(ev) {v_mae_ev:.4f} | {len(train_ds) / ep_t:.1f} rev/s", flush=True)
        if epoch == 1:
            print(f"  >> epoch 1 took {ep_t / 60:.1f} min -> full {args.epochs}-epoch run ~ {ep_t * args.epochs / 60:.0f} min", flush=True)
        if v_nll < best_val:
            best_val = v_nll
            torch.save(model.state_dict(), best_path)
            print(f"  >> new best val NLL {best_val:.4f} -> saved {best_path}", flush=True)
        history.append({'epoch': epoch, 'train_loss': agg['total'] / max(nb, 1), 'val_nll': v_nll,
                        'val_mae_median': v_mae_med, 'val_mae_ev': v_mae_ev, 'epoch_seconds': ep_t})
        with open(os.path.join(res_dir, 'history.json'), 'w') as fh:
            json.dump(history, fh, indent=2)
        if stop:
            break
    print(f"\nTraining finished in {time.time() - t_start:.0f}s. Best val NLL {best_val:.4f}", flush=True)

    # ---- single test evaluation with the best-val checkpoint
    model.load_state_dict(torch.load(best_path, map_location=device))
    tp, ty = predict(model, test_loader, device)
    preds = {
        'Model (discrete median)': median_pred(tp),
        'Model (expected value)': ev_pred(tp),
        'Baseline: global mean': np.full_like(ty, ctx.gmu),
        'Baseline: global median': np.full_like(ty, ctx.gmedian),
        'Baseline: hotel mean': test_ds.hotel_mu.astype(np.float64),
        'Baseline: CF signal only': test_ds.cf_pred.astype(np.float64),
    }
    results = {k: summarize(v, ty) for k, v in preds.items()}
    results['Model test NLL'] = nll_of(tp, ty)
    prior = np.bincount(np.clip(np.rint(ty) - 1, 0, 4).astype(int), minlength=5) / len(ty)
    results['Class-prior test NLL'] = nll_of(np.tile(prior, (len(ty), 1)), ty)

    print("\n" + "=" * 95)
    print(f"  TEST RESULTS (n={len(ty):,}) -- all methods scored on identical rows, no row filtering")
    print("=" * 95)
    print(f"{'Method':<30}{'MAE':>9}{'RMSE':>9}{'Acc(round)%':>14}{'Within1%':>11}")
    print("-" * 95)
    for name in preds:
        r = results[name]
        print(f"{name:<30}{r['MAE']:>9.4f}{r['RMSE']:>9.4f}{r['acc_round']:>14.2f}{r['within_1']:>11.2f}")
    print("-" * 95)
    print(f"Model NLL {results['Model test NLL']:.4f}  vs  class-prior NLL {results['Class-prior test NLL']:.4f}")

    err_m = np.abs(preds['Model (discrete median)'] - ty)
    ci_lines, beats_hotel = [], False
    for base_name in ['Baseline: hotel mean', 'Baseline: CF signal only', 'Baseline: global median']:
        d, lo_, hi_ = paired_bootstrap(err_m, np.abs(preds[base_name] - ty))
        verdict = 'model better' if hi_ < 0 else ('model worse' if lo_ > 0 else 'no significant difference')
        print(f"MAE(model) - MAE({base_name.split(': ')[1]}): {d:+.4f}  95% CI [{lo_:+.4f}, {hi_:+.4f}]  -> {verdict}")
        ci_lines.append(f"vs {base_name.split(': ')[1]}: {d:+.3f} [{lo_:+.3f},{hi_:+.3f}]")
        if base_name == 'Baseline: hotel mean':
            beats_hotel = hi_ < 0

    print("\nPer-star MAE (skew check):")
    print(f"{'Star':<6}{'n':>7}{'Model':>10}{'Hotel mean':>12}")
    err_h = np.abs(preds['Baseline: hotel mean'] - ty)
    for s in range(1, 6):
        m = np.rint(ty) == s
        if m.any():
            print(f"{s:<6}{int(m.sum()):>7}{err_m[m].mean():>10.3f}{err_h[m].mean():>12.3f}")
    print("=" * 95)

    with open(os.path.join(res_dir, 'metrics.json'), 'w') as f:
        json.dump({'args': vars(args), 'best_val_nll': best_val, 'test': results}, f, indent=2)
    torch.save(model.state_dict(), os.path.join(ckpt_dir, 'laya_kan_pfm_final.pt'))
    print(f"Saved {ckpt_dir}/best_val.pt, {ckpt_dir}/laya_kan_pfm_final.pt, {res_dir}/metrics.json", flush=True)

    good = beats_hotel and results['Model test NLL'] < results['Class-prior test NLL']
    if good or args.force_png:
        try:
            save_results_png(os.path.join(res_dir, 'results.png'), preds, results, ty, ci_lines, len(ty))
            print(f"Saved {res_dir}/results.png" + ("" if good else " (forced; model did NOT clearly beat the baselines)"), flush=True)
        except ImportError:
            print("matplotlib is not installed, so no PNG was made (metrics are in " + res_dir + "/metrics.json). "
                  "Run `pip install matplotlib` BEFORE the next run.", flush=True)
    else:
        print("PNG skipped: model did not beat the hotel-mean baseline with a CI fully below 0 "
              "and a better NLL than the class prior. Use --force_png to save anyway.", flush=True)


if __name__ == '__main__':
    main()