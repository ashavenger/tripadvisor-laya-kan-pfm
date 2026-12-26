import os
import sys
import json
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# Ensure UTF-8 output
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
# 1. BAYES-OPTIMAL CONTINUOUS MEDIAN PREDICTION FOR L1 / MAE
# ==============================================================================
def compute_continuous_median(probs):
    """
    Computes Bayes-optimal point predictor for L1 loss (MAE):
    Continuous median interpolated from cumulative distribution function (CDF).
    probs: [B, 5]
    """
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
# 2. INDUCTIVE DATASET (WITH HISTORY AGGREGATION & ZERO-LEAK MASKING)
# ==============================================================================
class InductiveTripAdvisorDataset(Dataset):
    def __init__(self, df, hotel_to_idx, price_mean, price_std, hotel_aspect_means, user_history_dict=None, max_hist=5):
        self.hotel_indices = torch.tensor([hotel_to_idx.get(h, 0) for h in df['hotel_id']], dtype=torch.long)
        
        # Log-normalized prices
        log_prices = np.log(np.maximum(df['price'].values, 0) + 1.0)
        norm_prices = (log_prices - price_mean) / (price_std + 1e-8)
        self.prices = torch.tensor(norm_prices, dtype=torch.float32).unsqueeze(-1)
        
        # Continuous Overall rating & mask
        raw_overall = df['overall_rating'].values
        self.overall_continuous = torch.tensor(raw_overall, dtype=torch.float32)
        self.overall_mask = torch.tensor((raw_overall >= 1.0).astype(np.float32), dtype=torch.float32)
        self.overall_class = torch.tensor(np.maximum(raw_overall - 1.0, 0.0).astype(np.int64), dtype=torch.long)
        
        # 7 Aspect ratings & mask
        aspect_cols = [
            'value_rating', 'rooms_rating', 'location_rating',
            'cleanliness_rating', 'front_desk_rating', 'service_rating', 'business_rating'
        ]
        raw_aspects = df[aspect_cols].values
        self.aspect_continuous = torch.tensor(raw_aspects, dtype=torch.float32)
        self.aspect_mask = torch.tensor((raw_aspects != -1.0).astype(np.float32), dtype=torch.float32)
        self.aspect_class = torch.tensor(np.maximum(raw_aspects - 1.0, 0.0).astype(np.int64), dtype=torch.long)
        
        # Precompute user histories (excluding target review!)
        self.user_ids = df['user_id'].values
        self.hotel_ids = df['hotel_id'].values
        self.max_hist = max_hist
        self.user_history_dict = user_history_dict if user_history_dict is not None else {}
        self.hotel_aspect_means = hotel_aspect_means # [num_hotels, 7]
        self.hotel_to_idx = hotel_to_idx

    def __len__(self):
        return len(self.hotel_indices)

    def __getitem__(self, idx):
        uid = self.user_ids[idx]
        hid = self.hotel_ids[idx]
        
        # Fetch past interactions for this user (excluding current review if same hotel)
        past_reviews = self.user_history_dict.get(uid, [])
        valid_past = [r for r in past_reviews if r['hotel_id'] != hid][:self.max_hist]
        
        hist_h_indices = torch.zeros(self.max_hist, dtype=torch.long)
        hist_aspect_residuals = torch.zeros(self.max_hist, 7, dtype=torch.float32)
        hist_mask = torch.zeros(self.max_hist, dtype=torch.float32)
        
        for i, rev in enumerate(valid_past):
            h_idx = self.hotel_to_idx.get(rev['hotel_id'], 0)
            hist_h_indices[i] = h_idx
            # Aspect residual against hotel mean
            h_mean = self.hotel_aspect_means[h_idx]
            rev_asp = rev['aspects'] # array of 7
            res = np.where(rev_asp != -1.0, rev_asp - h_mean, 0.0)
            hist_aspect_residuals[i] = torch.tensor(res, dtype=torch.float32)
            hist_mask[i] = 1.0
            
        return (
            self.hotel_indices[idx],
            self.prices[idx],
            hist_h_indices,
            hist_aspect_residuals,
            hist_mask,
            self.overall_continuous[idx],
            self.overall_class[idx],
            self.overall_mask[idx],
            self.aspect_continuous[idx],
            self.aspect_class[idx],
            self.aspect_mask[idx]
        )


# ==============================================================================
# 3. INDUCTIVE ARCHITECTURE (INMO-STYLE TEMPLATE + AGGREGATION + DROPOUTNET)
# ==============================================================================
class InductiveUserTower(nn.Module):
    """
    Inductive User Tower:
      - Template vector e_template for 0-history users.
      - Past interaction projection: Hotel ID (32) + Text (64) + Aspect Residual (7) -> 128-d.
      - Attention pooling over past interactions.
      - History Dropout (DropoutNet): randomly zero out history during training with p=0.5
        so network learns robust cold-start predictions.
      - NO target review aspect mask input (Zero-Leak).
    """
    def __init__(self, num_hotels, hotel_emb_dim=32, text_proj_dim=64, hidden_dim=128, history_dropout=0.5):
        super().__init__()
        self.template_vector = nn.Parameter(torch.randn(hidden_dim) * 0.05)
        
        # Past interaction feature dimension: 32 (hotel) + 64 (text) + 7 (aspect residual) = 103
        in_dim = hotel_emb_dim + text_proj_dim + 7
        self.hist_encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # Attention pooling query vector
        self.attn_query = nn.Parameter(torch.randn(hidden_dim) * 0.05)
        self.history_dropout = history_dropout
        self.hidden_dim = hidden_dim

    def forward(self, hist_h_emb, hist_t_emb, hist_residuals, hist_mask, training=True):
        B, max_h, _ = hist_residuals.shape
        
        # Concatenate history interaction features: [B, max_h, 103]
        hist_feats = torch.cat([hist_h_emb, hist_t_emb, hist_residuals], dim=-1)
        hist_reps = self.hist_encoder(hist_feats) # [B, max_h, 128]
        
        # Attention pooling
        # Score = hist_reps dot attn_query: [B, max_h]
        scores = torch.einsum('bmd,d->bm', hist_reps, self.attn_query) / (self.hidden_dim ** 0.5)
        # Mask out empty history slots
        scores = scores.masked_fill(hist_mask == 0.0, -1e9)
        attn_weights = torch.softmax(scores, dim=-1) # [B, max_h]
        
        # Aggregated history: [B, 128]
        has_history = (hist_mask.sum(dim=-1, keepdim=True) > 0).float()
        agg_hist = torch.einsum('bm,bmd->bd', attn_weights, hist_reps) * has_history
        
        # DropoutNet: randomly drop history during training
        if training and self.history_dropout > 0:
            keep_hist = (torch.rand(B, 1, device=agg_hist.device) > self.history_dropout).float()
            agg_hist = agg_hist * keep_hist
            
        # Combine template + aggregated history
        u_rep = self.template_vector.unsqueeze(0) + agg_hist
        return u_rep


class MultimodalHotelTower(nn.Module):
    def __init__(self, num_hotels, hotel_text_embeddings, emb_dim=32, hidden_dim=128):
        super().__init__()
        self.hotel_emb = nn.Embedding(num_hotels, emb_dim)
        self.hotel_bias = nn.Embedding(num_hotels, 1)
        nn.init.zeros_(self.hotel_bias.weight)
        
        self.price_proj = nn.Sequential(nn.Linear(1, 16), nn.GELU())
        self.register_buffer('hotel_text_emb', hotel_text_embeddings)
        self.text_proj = nn.Sequential(
            nn.Linear(384, 64),
            nn.LayerNorm(64),
            nn.GELU()
        )
        
        in_dim = emb_dim + 1 + 16 + 64 # 113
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


# ==============================================================================
# 4. MULTI-CRITERIA HEAD WITH WIDENED RESIDUAL OVERALL MLP & LOG-PRIOR INIT
# ==============================================================================
class WidenedMultiCriteriaHead(nn.Module):
    """
    - 7 Aspect Bilinear Subspace Projections (16-d each)
    - 5-class logits per aspect -> Expected Value r_k
    - NO 18-d bottleneck! Concatenates 7 aspect vectors (112-d) + 7 scores (7-d) + h_b + mu (2-d) = 121-d
    - Residual MLP: 121 -> 128 -> 64 -> 5 logits with residual skip connection
    - Final linear layer bias initialized to log class priors: log P(y=c)
    """
    def __init__(self, hidden_dim=128, subspace_dim=16, num_aspects=7, num_classes=5, log_class_priors=None):
        super().__init__()
        self.num_aspects = num_aspects
        self.num_classes = num_classes
        self.subspace_dim = subspace_dim
        
        self.W_u = nn.Parameter(torch.randn(num_aspects, hidden_dim, subspace_dim) * 0.05)
        self.W_i = nn.Parameter(torch.randn(num_aspects, hidden_dim, subspace_dim) * 0.05)
        
        self.aspect_classifier = nn.Sequential(
            nn.Linear(subspace_dim, 32),
            nn.GELU(),
            nn.Linear(32, num_classes)
        )
        
        # Widened Overall Head: [7 * 16 (112) + 7 aspect scores + 1 hotel bias] = 120
        overall_in_dim = num_aspects * subspace_dim + num_aspects + 1
        self.overall_mlp = nn.Sequential(
            nn.Linear(overall_in_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, num_classes)
        )
        # Skip connection from overall_in_dim to num_classes
        self.overall_skip = nn.Linear(overall_in_dim, num_classes)
        
        # Initialize bias to empirical log class priors if provided
        if log_class_priors is not None:
            with torch.no_grad():
                self.overall_mlp[-1].bias.copy_(log_class_priors)
                nn.init.zeros_(self.overall_skip.bias)
                
        self.register_buffer('star_values', torch.arange(1.0, 6.0, dtype=torch.float32))

    def forward(self, u_rep, h_rep, h_bias):
        # 1. Project into 7 aspect subspaces: [B, 7, 16]
        u_k = torch.einsum('bd,kdc->bkc', u_rep, self.W_u)
        i_k = torch.einsum('bd,kdc->bkc', h_rep, self.W_i)
        aspect_features = u_k * i_k # [B, 7, 16]
        
        # 2. Aspect 5-class logits & continuous Expected Value: [B, 7]
        aspect_logits = self.aspect_classifier(aspect_features) # [B, 7, 5]
        aspect_probs = torch.softmax(aspect_logits, dim=-1)
        aspect_ev = torch.sum(aspect_probs * self.star_values.view(1, 1, 5), dim=-1) # [B, 7]
        
        # 3. Widened overall representation (No 18-d bottleneck!)
        # Flatten aspect features: [B, 7 * 16 = 112]
        B = u_rep.shape[0]
        asp_flat = aspect_features.view(B, self.num_aspects * self.subspace_dim)
        
        # Concatenate: [112 (aspect reps) + 7 (aspect scores) + 1 (hotel bias)] = 120-d
        overall_input = torch.cat([asp_flat, aspect_ev, h_bias], dim=-1)
        
        # Residual MLP forward
        overall_logits = self.overall_mlp(overall_input) + self.overall_skip(overall_input)
        overall_probs = torch.softmax(overall_logits, dim=-1) # [B, 5]
        
        overall_ev = torch.sum(overall_probs * self.star_values.view(1, 5), dim=-1) # [B]
        overall_median = compute_continuous_median(overall_probs)                   # [B]
        
        return {
            'aspect_logits': aspect_logits,
            'aspect_probs': aspect_probs,
            'aspect_ev': aspect_ev,
            'overall_logits': overall_logits,
            'overall_probs': overall_probs,
            'overall_ev': overall_ev,
            'overall_median': overall_median
        }


# ==============================================================================
# 5. FULL INDUCTIVE MODEL
# ==============================================================================
class InductiveM2TNet(nn.Module):
    def __init__(self, num_hotels, hotel_text_embeddings, log_class_priors=None):
        super().__init__()
        self.hotel_tower = MultimodalHotelTower(num_hotels=num_hotels, hotel_text_embeddings=hotel_text_embeddings)
        self.user_tower = InductiveUserTower(num_hotels=num_hotels, hotel_emb_dim=32, text_proj_dim=64, hidden_dim=128)
        self.head = WidenedMultiCriteriaHead(hidden_dim=128, subspace_dim=16, num_aspects=7, num_classes=5, log_class_priors=log_class_priors)

    def forward(self, h_idx, price, hist_h_idx, hist_res, hist_mask, training=True):
        # 1. Hotel Tower
        h_rep, h_b, _, _ = self.hotel_tower(h_idx, price)
        
        # 2. History Hotel Embeddings & Text Projections
        B, max_h = hist_h_idx.shape
        flat_hist_h = hist_h_idx.view(-1)
        hist_h_emb = self.hotel_tower.hotel_emb(flat_hist_h).view(B, max_h, 32)
        flat_hist_t = self.hotel_tower.hotel_text_emb[flat_hist_h]
        hist_t_emb = self.hotel_tower.text_proj(flat_hist_t).view(B, max_h, 64)
        
        # 3. Inductive User Tower
        u_rep = self.user_tower(hist_h_emb, hist_t_emb, hist_res, hist_mask, training=training)
        
        # 4. Widened Head
        return self.head(u_rep, h_rep, h_b)


# ==============================================================================
# 6. UNWEIGHTED CE + L1 ON EXPECTED VALUE LOSS
# ==============================================================================
class UnweightedOrdinalLoss(nn.Module):
    """
    Drops inverse-frequency class weights so the optimization objective directly
    matches the 74% 4/5-star test evaluation distribution.
    Uses Unweighted CE + L1 on Expected Value (lambda_ev = 1.0).
    """
    def __init__(self, lambda_aspect=0.5, lambda_ev=1.0):
        super().__init__()
        self.lambda_aspect = lambda_aspect
        self.lambda_ev = lambda_ev

    def forward(self, preds, y_overall_cont, y_overall_cls, overall_mask, y_aspect_cont, y_aspect_cls, aspect_mask):
        # 1. Unweighted Overall CE
        o_mask_bool = overall_mask.bool()
        if o_mask_bool.sum() > 0:
            loss_ce_o = nn.functional.cross_entropy(preds['overall_logits'][o_mask_bool], y_overall_cls[o_mask_bool])
            ev_mae_o = (torch.abs(preds['overall_ev'] - y_overall_cont) * overall_mask).sum() / torch.clamp(overall_mask.sum(), min=1.0)
        else:
            loss_ce_o = torch.tensor(0.0, device=preds['overall_logits'].device)
            ev_mae_o = torch.tensor(0.0, device=preds['overall_logits'].device)
            
        # 2. Unweighted Masked Aspect CE
        B = preds['aspect_logits'].shape[0]
        asp_logits_flat = preds['aspect_logits'].view(B * 7, 5)
        asp_cls_flat = y_aspect_cls.view(B * 7)
        mask_flat = aspect_mask.view(B * 7).bool()
        
        if mask_flat.sum() > 0:
            loss_ce_a = nn.functional.cross_entropy(asp_logits_flat[mask_flat], asp_cls_flat[mask_flat])
        else:
            loss_ce_a = torch.tensor(0.0, device=preds['aspect_logits'].device)
            
        asp_ev_diff = torch.abs(preds['aspect_ev'] - y_aspect_cont) * aspect_mask
        ev_mae_a = asp_ev_diff.sum() / torch.clamp(aspect_mask.sum(), min=1.0)
        
        loss_ev = ev_mae_o + 0.5 * ev_mae_a
        total_loss = loss_ce_o + self.lambda_aspect * loss_ce_a + self.lambda_ev * loss_ev
        
        return total_loss, loss_ce_o.item(), loss_ce_a.item(), ev_mae_o.item()


# ==============================================================================
# 7. MICRO-RUN EXPERIMENT EXECUTION & BUCKETED REPORTING
# ==============================================================================
def run_experiment():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("======================================================================")
    print(f"  INDUCTIVE USER ENCODER + WIDENED HEAD MICRO-RUN (Device: {device})")
    print("======================================================================")
    
    train_df = pd.read_parquet('data/train.parquet')
    test_df = pd.read_parquet('data/test.parquet')

    # Hotel index mapping
    with open('data/hotel_to_idx.json', 'r') as f:
        hotel_to_idx = json.load(f)
    num_hotels = len(hotel_to_idx) + 1
    hotel_text_emb = torch.load('data/hotel_text_embeddings.pt', map_location='cpu', weights_only=True)

    # Precompute hotel aspect means
    aspect_cols = ['value_rating', 'rooms_rating', 'location_rating', 'cleanliness_rating', 'front_desk_rating', 'service_rating', 'business_rating']
    hotel_aspect_means = np.full((num_hotels, 7), 4.0, dtype=np.float32)
    for hid, g in train_df.groupby('hotel_id'):
        if hid in hotel_to_idx:
            h_idx = hotel_to_idx[hid]
            for k, col in enumerate(aspect_cols):
                vals = g[g[col] >= 1.0][col]
                if len(vals) > 0:
                    hotel_aspect_means[h_idx, k] = vals.mean()

    # Precompute user history dictionary from train set
    print("Indexing user past review histories from training data...")
    user_history_dict = {}
    for row in train_df[['user_id', 'hotel_id'] + aspect_cols].itertuples(index=False):
        uid = row[0]
        hid = row[1]
        asps = np.array(row[2:], dtype=np.float32)
        if uid not in user_history_dict:
            user_history_dict[uid] = []
        user_history_dict[uid].append({'hotel_id': hid, 'aspects': asps})

    # Log class priors from train set
    valid_train = train_df[train_df['overall_rating'] >= 1.0]
    classes, counts = np.unique(valid_train['overall_rating'].values.astype(int) - 1, return_counts=True)
    priors = counts / counts.sum()
    log_priors = torch.tensor(np.log(priors + 1e-8), dtype=torch.float32).to(device)
    print(f"Empirical class distribution (1..5): {np.round(priors * 100, 1)}%")

    # Sample 2,500 training reviews and 200 test reviews
    train_counts_per_user = train_df['user_id'].value_counts()
    test_df_copy = test_df[test_df['overall_rating'] >= 1.0].copy()
    test_df_copy['train_count'] = test_df_copy['user_id'].map(train_counts_per_user).fillna(0)

    # Stratified test set across all 4 cold-start buckets: 0, 1, 2-4, 5+
    test_b0 = test_df_copy[test_df_copy['train_count'] == 0].sample(min(80, len(test_df_copy[test_df_copy['train_count'] == 0])), random_state=42)
    test_b1 = test_df_copy[test_df_copy['train_count'] == 1].sample(min(40, len(test_df_copy[test_df_copy['train_count'] == 1])), random_state=42)
    test_b2 = test_df_copy[(test_df_copy['train_count'] >= 2) & (test_df_copy['train_count'] <= 4)].sample(min(40, len(test_df_copy[(test_df_copy['train_count'] >= 2) & (test_df_copy['train_count'] <= 4)])), random_state=42)
    test_b5 = test_df_copy[test_df_copy['train_count'] >= 5].sample(min(40, len(test_df_copy[test_df_copy['train_count'] >= 5])), random_state=42)
    test_mini = pd.concat([test_b0, test_b1, test_b2, test_b5]).sample(frac=1.0, random_state=42).reset_index(drop=True)

    train_mini = train_df.sample(2500, random_state=42).reset_index(drop=True)
    print(f"Mini-train: {len(train_mini)} samples | Mini-test: {len(test_mini)} samples (Stratified cold-start buckets)")

    # Price stats
    log_prices = np.log(np.maximum(train_df['price'].values, 0) + 1.0)
    p_mean, p_std = float(np.mean(log_prices)), float(np.std(log_prices))

    # Datasets
    train_ds = InductiveTripAdvisorDataset(train_mini, hotel_to_idx, p_mean, p_std, hotel_aspect_means, user_history_dict, max_hist=5)
    test_ds = InductiveTripAdvisorDataset(test_mini, hotel_to_idx, p_mean, p_std, hotel_aspect_means, user_history_dict, max_hist=5)

    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=len(test_mini), shuffle=False)

    # Initialize Inductive Model
    model = InductiveM2TNet(num_hotels=num_hotels, hotel_text_embeddings=hotel_text_emb, log_class_priors=log_priors).to(device)
    criterion = UnweightedOrdinalLoss(lambda_aspect=0.5, lambda_ev=1.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)

    print("\n--- Training Inductive Architecture (5 Epochs) ---")
    start_time = time.time()
    for epoch in range(1, 6):
        model.train()
        tot_loss, ce_o, ce_a, ev_o = 0.0, 0.0, 0.0, 0.0
        n_b = 0
        for batch in train_loader:
            h_idx, p, hist_h, hist_res, hist_mask, y_o_cont, y_o_cls, o_mask, y_a_cont, y_a_cls, a_mask = [b.to(device) for b in batch]
            optimizer.zero_grad()
            preds = model(h_idx, p, hist_h, hist_res, hist_mask, training=True)
            loss, l_ce_o, l_ce_a, l_ev_o = criterion(preds, y_o_cont, y_o_cls, o_mask, y_a_cont, y_a_cls, a_mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            tot_loss += loss.item()
            ce_o += l_ce_o
            ce_a += l_ce_a
            ev_o += l_ev_o
            n_b += 1
            
        print(f"Epoch {epoch}/5 | Loss: {tot_loss/n_b:.4f} | Unweighted CE: {ce_o/n_b:.3f} | Train EV-MAE: {ev_o/n_b:.3f}")
        
    print(f"Training completed in {time.time() - start_time:.2f} seconds.")

    # ==============================================================================
    # 8. BUCKETED EVALUATION & COMPARISON: MEAN (EV) VS MEDIAN INFERENCE
    # ==============================================================================
    print("\n======================================================================")
    print("  EVALUATION ACROSS USER HISTORY BUCKETS (0, 1, 2-4, 5+ REVIEWS)      ")
    print("======================================================================")
    model.eval()
    with torch.no_grad():
        for batch in test_loader:
            h_idx, p, hist_h, hist_res, hist_mask, y_o_cont, y_o_cls, o_mask, y_a_cont, y_a_cls, a_mask = [b.to(device) for b in batch]
            preds = model(h_idx, p, hist_h, hist_res, hist_mask, training=False)
            
            pred_ev = preds['overall_ev'].cpu().numpy()
            pred_med = preds['overall_median'].cpu().numpy()
            true_o = y_o_cont.cpu().numpy()
            
            # Map test buckets
            test_mini['pred_ev'] = pred_ev
            test_mini['pred_med'] = pred_med
            test_mini['true_o'] = true_o
            test_mini['err_ev'] = np.abs(pred_ev - true_o)
            test_mini['err_med'] = np.abs(pred_med - true_o)
            
            def get_bucket(c):
                if c == 0: return '0'
                elif c == 1: return '1'
                elif c <= 4: return '2-4'
                else: return '5+'
            test_mini['bucket'] = test_mini['train_count'].apply(get_bucket)
            
            print(f"{'Cold-Start Bucket':<20} | {'Count':<6} | {'Mean (EV) MAE':<14} | {'Median MAE':<12} | {'Optimal Delta'}")
            print("-" * 72)
            
            for b in ['0', '1', '2-4', '5+']:
                sub = test_mini[test_mini['bucket'] == b]
                mae_ev = sub['err_ev'].mean()
                mae_med = sub['err_med'].mean()
                delta = mae_med - mae_ev
                tag = " (Median better)" if delta < 0 else " (Mean better)"
                print(f"Bucket {b:<13} | {len(sub):<6} | {mae_ev:<14.4f} | {mae_med:<12.4f} | {delta:+.4f}{tag}")
                
            print("-" * 72)
            overall_ev_mae = test_mini['err_ev'].mean()
            overall_med_mae = test_mini['err_med'].mean()
            print(f"{'OVERALL TEST MAE':<20} | {len(test_mini):<6} | {overall_ev_mae:<14.4f} | {overall_med_mae:<12.4f} | {overall_med_mae - overall_ev_mae:+.4f}")
            print("======================================================================")

if __name__ == '__main__':
    run_experiment()
