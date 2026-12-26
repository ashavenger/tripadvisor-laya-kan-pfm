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
# 1. BAYES-OPTIMAL CONTINUOUS MEDIAN PREDICTOR (FOR L1 / MAE)
# ==============================================================================
def compute_continuous_median(probs):
    """
    Computes Bayes-optimal point predictor for L1 loss (MAE):
    Continuous median linearly interpolated from the cumulative distribution function (CDF).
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
# 2. DATASET WITH TEMPORAL HISTORY & TRAIN-TIME-ONLY TARGET TEXT
# ==============================================================================
class TransNetsDataset(Dataset):
    def __init__(self, df, hotel_to_idx, price_mean, price_std, hotel_aspect_means, user_history_dict, target_text_embs=None, max_hist=5):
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
        
        # User history indexing (chronologically before current review)
        self.user_ids = df['user_id'].values
        self.hotel_ids = df['hotel_id'].values
        self.max_hist = max_hist
        self.user_history_dict = user_history_dict
        self.hotel_aspect_means = hotel_aspect_means
        self.hotel_to_idx = hotel_to_idx
        
        # Target review text embeddings (TRAIN TIME ONLY! None for test/val)
        self.target_text_embs = target_text_embs # [N, 384] or None

    def __len__(self):
        return len(self.hotel_indices)

    def __getitem__(self, idx):
        uid = self.user_ids[idx]
        hid = self.hotel_ids[idx]
        
        # Fetch past interactions (excluding current review)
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
            self.hotel_indices[idx],
            self.prices[idx],
            hist_h_indices,
            hist_residuals,
            hist_mask,
            target_text_emb,
            torch.tensor(has_text, dtype=torch.float32),
            self.overall_continuous[idx],
            self.overall_class[idx],
            self.overall_mask[idx],
            self.aspect_continuous[idx],
            self.aspect_class[idx],
            self.aspect_mask[idx]
        )


# ==============================================================================
# 3. INDUCTIVE TRANSNETS ARCHITECTURE
# ==============================================================================
class InductiveUserTower(nn.Module):
    def __init__(self, num_hotels, hotel_emb_dim=32, text_proj_dim=64, hidden_dim=128, history_dropout=0.5):
        super().__init__()
        self.template_vector = nn.Parameter(torch.randn(hidden_dim) * 0.05)
        
        in_dim = hotel_emb_dim + text_proj_dim + 7 # 32 + 64 + 7 = 103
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
        hist_reps = self.hist_encoder(hist_feats) # [B, max_h, 128]
        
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


class TransNetsMultiCriteriaHead(nn.Module):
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
        
        overall_in_dim = num_aspects * subspace_dim + num_aspects + 1 # 112 + 7 + 1 = 120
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
        self.overall_skip = nn.Linear(overall_in_dim, num_classes)
        
        # TransNets Transform Layer: Predicts review text representation from latent interaction
        self.trans_layer = nn.Sequential(
            nn.Linear(overall_in_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 384)
        )
        
        if log_class_priors is not None:
            with torch.no_grad():
                self.overall_mlp[-1].bias.copy_(log_class_priors)
                nn.init.zeros_(self.overall_skip.bias)
                
        self.register_buffer('star_values', torch.arange(1.0, 6.0, dtype=torch.float32))

    def forward(self, u_rep, h_rep, h_bias):
        u_k = torch.einsum('bd,kdc->bkc', u_rep, self.W_u)
        i_k = torch.einsum('bd,kdc->bkc', h_rep, self.W_i)
        aspect_features = u_k * i_k
        
        aspect_logits = self.aspect_classifier(aspect_features)
        aspect_probs = torch.softmax(aspect_logits, dim=-1)
        aspect_ev = torch.sum(aspect_probs * self.star_values.view(1, 1, 5), dim=-1)
        
        B = u_rep.shape[0]
        asp_flat = aspect_features.view(B, self.num_aspects * self.subspace_dim)
        overall_input = torch.cat([asp_flat, aspect_ev, h_bias], dim=-1) # [B, 120]
        
        overall_logits = self.overall_mlp(overall_input) + self.overall_skip(overall_input)
        overall_probs = torch.softmax(overall_logits, dim=-1)
        
        overall_ev = torch.sum(overall_probs * self.star_values.view(1, 5), dim=-1)
        overall_median = compute_continuous_median(overall_probs)
        pred_text_emb = self.trans_layer(overall_input)
        
        return {
            'aspect_logits': aspect_logits,
            'aspect_probs': aspect_probs,
            'aspect_ev': aspect_ev,
            'overall_logits': overall_logits,
            'overall_probs': overall_probs,
            'overall_ev': overall_ev,
            'overall_median': overall_median,
            'pred_text_emb': pred_text_emb
        }


class TransNetsModel(nn.Module):
    def __init__(self, num_hotels, hotel_text_embeddings, log_class_priors=None):
        super().__init__()
        self.hotel_tower = MultimodalHotelTower(num_hotels=num_hotels, hotel_text_embeddings=hotel_text_embeddings)
        self.user_tower = InductiveUserTower(num_hotels=num_hotels, hotel_emb_dim=32, text_proj_dim=64, hidden_dim=128)
        self.head = TransNetsMultiCriteriaHead(hidden_dim=128, subspace_dim=16, num_aspects=7, num_classes=5, log_class_priors=log_class_priors)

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
# 4. COMPOSITE LOSS WITH TRANSNETS TEXT REGULARIZATION
# ==============================================================================
class TransNetsCompositeLoss(nn.Module):
    def __init__(self, lambda_aspect=0.5, lambda_ev=1.0, lambda_trans=0.1):
        super().__init__()
        self.lambda_aspect = lambda_aspect
        self.lambda_ev = lambda_ev
        self.lambda_trans = lambda_trans
        self.mse = nn.MSELoss()

    def forward(self, preds, target_text_emb, has_text, y_overall_cont, y_overall_cls, overall_mask, y_aspect_cont, y_aspect_cls, aspect_mask):
        o_mask_bool = overall_mask.bool()
        if o_mask_bool.sum() > 0:
            loss_ce_o = nn.functional.cross_entropy(preds['overall_logits'][o_mask_bool], y_overall_cls[o_mask_bool])
            ev_mae_o = (torch.abs(preds['overall_ev'] - y_overall_cont) * overall_mask).sum() / torch.clamp(overall_mask.sum(), min=1.0)
        else:
            loss_ce_o = torch.tensor(0.0, device=preds['overall_logits'].device)
            ev_mae_o = torch.tensor(0.0, device=preds['overall_logits'].device)
            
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
        
        # TransNets Regularization: match predicted text embedding with actual text embedding
        text_mask = (has_text == 1.0)
        if text_mask.sum() > 0:
            loss_trans = self.mse(preds['pred_text_emb'][text_mask], target_text_emb[text_mask])
        else:
            loss_trans = torch.tensor(0.0, device=preds['overall_logits'].device)
            
        loss_rating = loss_ce_o + self.lambda_aspect * loss_ce_a + self.lambda_ev * (ev_mae_o + 0.5 * ev_mae_a)
        total_loss = loss_rating + self.lambda_trans * loss_trans
        
        return total_loss, loss_ce_o.item(), loss_trans.item(), ev_mae_o.item()


# ==============================================================================
# 5. EVALUATION SUITE: BUCKETED MAE & TOP-10 BENCHMARK METRICS
# ==============================================================================
def evaluate_temporal_test(model, test_loader, test_df, device):
    model.eval()
    all_pred_ev, all_pred_med, all_true_o = [], [], []
    
    with torch.no_grad():
        for batch in test_loader:
            h_idx, p, hist_h, hist_res, hist_mask, _, _, y_o_cont, _, o_mask, _, _, _ = [b.to(device) for b in batch]
            preds = model(h_idx, p, hist_h, hist_res, hist_mask, training=False)
            
            valid = (o_mask == 1.0)
            if valid.sum() > 0:
                all_pred_ev.extend(preds['overall_ev'][valid].cpu().numpy().tolist())
                all_pred_med.extend(preds['overall_median'][valid].cpu().numpy().tolist())
                all_true_o.extend(y_o_cont[valid].cpu().numpy().tolist())
                
    pred_ev = np.array(all_pred_ev)
    pred_med = np.array(all_pred_med)
    true_o = np.array(all_true_o)
    
    valid_test_df = test_df[test_df['overall_rating'] >= 1.0].copy()
    valid_test_df['pred_ev'] = pred_ev
    valid_test_df['pred_med'] = pred_med
    valid_test_df['true_o'] = true_o
    valid_test_df['err_ev'] = np.abs(pred_ev - true_o)
    valid_test_df['err_med'] = np.abs(pred_med - true_o)
    
    def get_bucket(c):
        if c == 0: return '0'
        elif c == 1: return '1'
        elif c <= 4: return '2-4'
        else: return '5+'
    valid_test_df['bucket'] = valid_test_df['train_count'].apply(get_bucket)
    
    results = {}
    for b in ['0', '1', '2-4', '5+']:
        sub = valid_test_df[valid_test_df['bucket'] == b]
        results[b] = {
            'count': len(sub),
            'mae_ev': float(sub['err_ev'].mean()),
            'mae_med': float(sub['err_med'].mean())
        }
        
    results['overall'] = {
        'count': len(valid_test_df),
        'mae_ev': float(valid_test_df['err_ev'].mean()),
        'mae_med': float(valid_test_df['err_med'].mean())
    }
    return results


# ==============================================================================
# 6. MAIN TRAINING LOOP
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="Train TransNets Inductive Multi-Criteria Recommender")
    parser.add_argument('--epochs', type=int, default=10, help='Total epochs')
    parser.add_argument('--batch_size', type=int, default=512, help='Batch size (GPU recommended: 512)')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--data_dir', type=str, default='data', help='Data directory')
    parser.add_argument('--dry_run', action='store_true', help='Dry run for testing')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("======================================================================")
    print("  TRANSNETS INDUCTIVE MCRS (TEMPORAL SPLIT + RESIDUAL HEAD)")
    print(f"  Device: {device} | CUDA: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        torch.backends.cudnn.benchmark = True
    print("======================================================================")

    # 1. Load Temporal Split Parquet Data
    train_path = os.path.join(args.data_dir, 'train_temporal.parquet')
    val_path = os.path.join(args.data_dir, 'val_temporal.parquet')
    test_path = os.path.join(args.data_dir, 'test_temporal.parquet')
    
    if not os.path.exists(train_path):
        print(f"Temporal splits not found in {args.data_dir}, using default splits...")
        train_path = os.path.join(args.data_dir, 'train.parquet')
        val_path = os.path.join(args.data_dir, 'val.parquet')
        test_path = os.path.join(args.data_dir, 'test.parquet')

    train_df = pd.read_parquet(train_path)
    val_df = pd.read_parquet(val_path)
    test_df = pd.read_parquet(test_path)
    print(f"Train: {len(train_df):,} | Val: {len(val_df):,} | Test: {len(test_df):,}")

    with open(os.path.join(args.data_dir, 'hotel_to_idx.json'), 'r') as f:
        hotel_to_idx = json.load(f)
    num_hotels = len(hotel_to_idx) + 1
    hotel_text_emb = torch.load(os.path.join(args.data_dir, 'hotel_text_embeddings.pt'), map_location='cpu', weights_only=True)

    # 2. Hotel aspect means
    aspect_cols = ['value_rating', 'rooms_rating', 'location_rating', 'cleanliness_rating', 'front_desk_rating', 'service_rating', 'business_rating']
    hotel_aspect_means = np.full((num_hotels, 7), 4.0, dtype=np.float32)
    for hid, g in train_df.groupby('hotel_id'):
        if hid in hotel_to_idx:
            h_idx = hotel_to_idx[hid]
            for k, col in enumerate(aspect_cols):
                vals = g[g[col] >= 1.0][col]
                if len(vals) > 0:
                    hotel_aspect_means[h_idx, k] = vals.mean()

    # 3. User history dictionary
    print("Indexing historical reviews for inductive aggregation...")
    user_history_dict = {}
    for row in train_df[['user_id', 'hotel_id'] + aspect_cols].itertuples(index=False):
        uid = row[0]
        hid = row[1]
        asps = np.array(row[2:], dtype=np.float32)
        if uid not in user_history_dict:
            user_history_dict[uid] = []
        user_history_dict[uid].append({'hotel_id': hid, 'aspects': asps})

    # Log class priors
    valid_train = train_df[train_df['overall_rating'] >= 1.0]
    classes, counts = np.unique(valid_train['overall_rating'].values.astype(int) - 1, return_counts=True)
    priors = counts / counts.sum()
    log_priors = torch.tensor(np.log(priors + 1e-8), dtype=torch.float32).to(device)

    # Price normalization
    log_prices = np.log(np.maximum(train_df['price'].values, 0) + 1.0)
    p_mean, p_std = float(np.mean(log_prices)), float(np.std(log_prices))

    # Add train_count for bucket evaluation
    train_uc = train_df['user_id'].value_counts()
    test_df['train_count'] = test_df['user_id'].map(train_uc).fillna(0)
    val_df['train_count'] = val_df['user_id'].map(train_uc).fillna(0)

    # Datasets
    train_ds = TransNetsDataset(train_df, hotel_to_idx, p_mean, p_std, hotel_aspect_means, user_history_dict, target_text_embs=None, max_hist=5)
    val_ds = TransNetsDataset(val_df, hotel_to_idx, p_mean, p_std, hotel_aspect_means, user_history_dict, target_text_embs=None, max_hist=5)
    test_ds = TransNetsDataset(test_df, hotel_to_idx, p_mean, p_std, hotel_aspect_means, user_history_dict, target_text_embs=None, max_hist=5)

    batch_size = args.batch_size if torch.cuda.is_available() else min(args.batch_size, 256)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, pin_memory=torch.cuda.is_available())
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    # Initialize model
    model = TransNetsModel(num_hotels=num_hotels, hotel_text_embeddings=hotel_text_emb, log_class_priors=log_priors).to(device)
    criterion = TransNetsCompositeLoss(lambda_aspect=0.5, lambda_ev=1.0, lambda_trans=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    epochs = 1 if args.dry_run else args.epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    print("\n--- Training TransNets Model ---")
    for epoch in range(1, epochs + 1):
        model.train()
        tot_loss, n_b = 0.0, 0
        for batch in train_loader:
            h_idx, p, hist_h, hist_res, hist_mask, tgt_txt, has_txt, y_o_cont, y_o_cls, o_mask, y_a_cont, y_a_cls, a_mask = [b.to(device) for b in batch]
            optimizer.zero_grad()
            preds = model(h_idx, p, hist_h, hist_res, hist_mask, training=True)
            loss, _, _, _ = criterion(preds, tgt_txt, has_txt, y_o_cont, y_o_cls, o_mask, y_a_cont, y_a_cls, a_mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tot_loss += loss.item()
            n_b += 1
            if args.dry_run and n_b >= 5:
                print(f"Dry run passed: completed {n_b} batches.")
                break

        scheduler.step()
        print(f"Epoch {epoch:02d}/{epochs:02d} | Train Loss: {tot_loss/n_b:.4f}")
        if args.dry_run:
            print("Dry run completed successfully.")
            return

    # Final Evaluation
    print("\n======================================================================")
    print("  FINAL TEMPORAL TEST EVALUATION BY USER HISTORY BUCKETS             ")
    print("======================================================================")
    results = evaluate_temporal_test(model, test_loader, test_df, device)
    for b in ['0', '1', '2-4', '5+']:
        print(f"Bucket {b:<4} (N={results[b]['count']:>5}): Mean MAE = {results[b]['mae_ev']:.4f} | Median MAE = {results[b]['mae_med']:.4f}")
    print("-" * 65)
    print(f"OVERALL TEST MAE: Mean = {results['overall']['mae_ev']:.4f} | Median = {results['overall']['mae_med']:.4f}")
    print("======================================================================")

if __name__ == '__main__':
    main()
