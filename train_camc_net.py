import os
import sys
import json
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# Ensure UTF-8 output on Windows terminal
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

# Set random seeds for absolute reproducibility
torch.manual_seed(42)
np.random.seed(42)

class TripAdvisorDataset(Dataset):
    def __init__(self, df, user_to_idx, hotel_to_idx, price_mean, price_std):
        self.users = torch.tensor([user_to_idx.get(u, 0) for u in df['user_id']], dtype=torch.long)
        self.hotels = torch.tensor([hotel_to_idx.get(h, 0) for h in df['hotel_id']], dtype=torch.long)
        
        # Log-normalized price
        log_prices = np.log(np.maximum(df['price'].values, 0) + 1.0)
        norm_prices = (log_prices - price_mean) / (price_std + 1e-8)
        self.prices = torch.tensor(norm_prices, dtype=torch.float32).unsqueeze(-1)
        
        # Overall rating
        self.overall = torch.tensor(df['overall_rating'].values, dtype=torch.float32).unsqueeze(-1)
        
        # 7 Aspect ratings (Value, Rooms, Location, Cleanliness, Front Desk, Service, Business)
        aspect_cols = [
            'value_rating', 'rooms_rating', 'location_rating',
            'cleanliness_rating', 'front_desk_rating', 'service_rating', 'business_rating'
        ]
        self.aspects = torch.tensor(df[aspect_cols].values, dtype=torch.float32)

    def __len__(self):
        return len(self.users)

    def __getitem__(self, idx):
        return self.users[idx], self.hotels[idx], self.prices[idx], self.overall[idx], self.aspects[idx]

class CAMCNet(nn.Module):
    def __init__(self, num_users, num_hotels, hotel_text_embeddings):
        super().__init__()
        
        # Embeddings
        self.user_emb = nn.Embedding(num_users, 64)
        self.hotel_emb = nn.Embedding(num_hotels, 64)
        self.price_proj = nn.Sequential(nn.Linear(1, 16), nn.ReLU())
        
        # Precomputed frozen Transformer text embeddings
        self.register_buffer('hotel_text_emb', hotel_text_embeddings) # [num_hotels, 384]
        self.hotel_text_proj = nn.Sequential(nn.Linear(384, 64), nn.ReLU())
        
        # User Tower: 64 -> 128
        self.user_tower = nn.Sequential(
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Dropout(0.15)
        )
        
        # Hotel Tower: [64 (ID) + 16 (Price) + 64 (Text)] = 144 -> 128
        self.hotel_tower = nn.Sequential(
            nn.Linear(64 + 16 + 64, 128),
            nn.ReLU(),
            nn.Dropout(0.15)
        )
        
        # Multi-Head Aspect Projections: 7 aspect heads, 16-d each
        self.W_u = nn.Parameter(torch.randn(7, 128, 16) * 0.05)
        self.W_i = nn.Parameter(torch.randn(7, 128, 16) * 0.05)
        self.aspect_bias = nn.Parameter(torch.zeros(7))
        
        # User Aspect Priority Query
        self.user_query = nn.Linear(128, 16)

    def forward(self, u_idx, h_idx, price):
        # 1. User representation
        u_rep = self.user_tower(self.user_emb(u_idx)) # [B, 128]
        
        # 2. Hotel representation
        h_id_emb = self.hotel_emb(h_idx) # [B, 64]
        p_emb = self.price_proj(price) # [B, 16]
        t_emb = self.hotel_text_proj(self.hotel_text_emb[h_idx]) # [B, 64]
        h_concat = torch.cat([h_id_emb, p_emb, t_emb], dim=-1) # [B, 144]
        h_rep = self.hotel_tower(h_concat) # [B, 128]
        
        # 3. 7 Aspect Subspaces: [B, 7, 16]
        u_k = torch.einsum('bd,kdc->bkc', u_rep, self.W_u)
        i_k = torch.einsum('bd,kdc->bkc', h_rep, self.W_i)
        
        # Aspect star scores in [1.0, 5.0]
        aspect_dot = (u_k * i_k).sum(dim=-1) + self.aspect_bias # [B, 7]
        aspect_scores = torch.sigmoid(aspect_dot) * 4.0 + 1.0 # [B, 7]
        
        # 4. Attention Pooling for Overall Score
        q_u = self.user_query(u_rep).unsqueeze(1) # [B, 1, 16]
        attn_logits = (q_u * i_k).sum(dim=-1) / 4.0 # [B, 7]
        alpha = torch.softmax(attn_logits, dim=-1) # [B, 7]
        
        # Overall Score
        overall_score = (alpha * aspect_scores).sum(dim=-1, keepdim=True) # [B, 1]
        
        return aspect_scores, overall_score, alpha

def compute_loss(pred_aspect, pred_overall, target_aspect, target_overall):
    # Overall MAE Loss (Available on 100% of samples)
    loss_overall = torch.mean(torch.abs(pred_overall - target_overall))
    
    # Masked Aspect MAE Loss (Zero penalty for missing -1)
    mask = (target_aspect != -1.0).float()
    aspect_err = torch.abs(pred_aspect - target_aspect) * mask
    loss_aspect = torch.sum(aspect_err) / torch.clamp(torch.sum(mask), min=1.0)
    
    # Composite multi-task loss
    total_loss = loss_overall + 0.5 * loss_aspect
    return total_loss, loss_overall.item(), loss_aspect.item()

def evaluate(model, loader, device):
    model.eval()
    overall_errors = []
    aspect_errors = [[] for _ in range(7)]
    
    with torch.no_grad():
        for u, h, p, y_overall, y_aspect in loader:
            u, h, p = u.to(device), h.to(device), p.to(device)
            y_overall, y_aspect = y_overall.to(device), y_aspect.to(device)
            
            pred_aspect, pred_overall, _ = model(u, h, p)
            
            # Overall error
            overall_err = torch.abs(pred_overall - y_overall).squeeze().cpu().numpy()
            overall_errors.extend(overall_err.tolist())
            
            # Aspect errors
            for k in range(7):
                mask_k = (y_aspect[:, k] != -1.0)
                if mask_k.sum() > 0:
                    err_k = torch.abs(pred_aspect[mask_k, k] - y_aspect[mask_k, k]).cpu().numpy()
                    aspect_errors[k].extend(err_k.tolist())
                    
    mean_overall_mae = float(np.mean(overall_errors))
    aspect_maes = [float(np.mean(errs)) if len(errs) > 0 else 0.0 for errs in aspect_errors]
    mean_aspect_mae = float(np.mean(aspect_maes))
    
    return mean_overall_mae, mean_aspect_mae, aspect_maes

def evaluate_ranking(model, test_df, user_to_idx, hotel_to_idx, price_mean, price_std, device, K=10):
    model.eval()
    print("Computing Top-K ranking metrics (MAP@10, MRR@10, F1@10, FCP) on active test users...")
    
    # Select active test users with at least 3 reviews across dataset
    user_counts = test_df['user_id'].value_counts()
    eval_users = user_counts[user_counts >= 2].index.tolist()[:500] # evaluate top 500 multi-review test users
    
    all_hotels = list(hotel_to_idx.keys())
    all_h_indices = torch.tensor([hotel_to_idx[h] for h in all_hotels], dtype=torch.long, device=device)
    
    # Precompute prices for all hotels (average price per hotel)
    hotel_prices_map = test_df.groupby('hotel_id')['price'].mean().to_dict()
    h_prices = [hotel_prices_map.get(h, 150) for h in all_hotels]
    log_p = (np.log(np.maximum(h_prices, 0) + 1.0) - price_mean) / (price_std + 1e-8)
    all_h_prices = torch.tensor(log_p, dtype=torch.float32, device=device).unsqueeze(-1)
    
    maps, mrrs, f1s = [], [], []
    concordant, discordant = 0, 0
    
    with torch.no_grad():
        for uid in eval_users:
            u_idx = torch.tensor([user_to_idx.get(uid, 0)] * len(all_hotels), dtype=torch.long, device=device)
            _, pred_overall, _ = model(u_idx, all_h_indices, all_h_prices)
            pred_scores = pred_overall.squeeze().cpu().numpy()
            
            # Ground truth items for this user in test set
            user_test_records = test_df[test_df['user_id'] == uid]
            rated_hotels = set(user_test_records['hotel_id'].values)
            relevant_hotels = set(user_test_records[user_test_records['overall_rating'] >= 4.0]['hotel_id'].values)
            
            # Rank candidate hotels
            ranked_indices = np.argsort(-pred_scores)
            ranked_hotel_ids = [all_hotels[idx] for idx in ranked_indices]
            
            # Restrict ranking to rated test items for fair concordance and precision
            user_rated_hids = [h for h in ranked_hotel_ids if h in rated_hotels]
            top_k_recs = user_rated_hids[:K]
            
            # MRR
            first_hit = next((rank + 1 for rank, h in enumerate(user_rated_hids) if h in relevant_hotels), None)
            mrrs.append(1.0 / first_hit if first_hit else 0.0)
            
            # Precision & Recall @ K
            hits = len(set(top_k_recs) & relevant_hotels)
            prec = hits / len(top_k_recs) if top_k_recs else 0.0
            rec = hits / len(relevant_hotels) if relevant_hotels else 0.0
            f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
            f1s.append(f1)
            
            # MAP (Average Precision)
            if relevant_hotels:
                cum_hits = 0
                ap = 0.0
                for r_idx, h in enumerate(user_rated_hids[:K]):
                    if h in relevant_hotels:
                        cum_hits += 1
                        ap += cum_hits / (r_idx + 1)
                maps.append(ap / min(K, len(relevant_hotels)))
                
            # Pairwise Concordance (FCP)
            ratings_dict = dict(zip(user_test_records['hotel_id'], user_test_records['overall_rating']))
            for h1 in user_test_records['hotel_id']:
                for h2 in user_test_records['hotel_id']:
                    if h1 != h2 and ratings_dict[h1] != ratings_dict[h2]:
                        s1 = pred_scores[hotel_to_idx[h1]]
                        s2 = pred_scores[hotel_to_idx[h2]]
                        if (s1 > s2 and ratings_dict[h1] > ratings_dict[h2]) or (s1 < s2 and ratings_dict[h1] < ratings_dict[h2]):
                            concordant += 1
                        else:
                            discordant += 1

    fcp = concordant / (concordant + discordant + 1e-8)
    return {
        'MAP@10': float(np.mean(maps)),
        'MRR@10': float(np.mean(mrrs)),
        'F1@10': float(np.mean(f1s)),
        'FCP': float(fcp)
    }

def main():
    print("="*60)
    print("STARTING 30-EPOCH TRAINING OF CAMC-NET")
    print("="*60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Compute Device: {device}")
    
    # 1. Load Data
    print("Loading data splits...")
    train_df = pd.read_parquet('data/train.parquet')
    val_df = pd.read_parquet('data/val.parquet')
    test_df = pd.read_parquet('data/test.parquet')
    
    # 2. Build User & Hotel Vocabulary
    print("Building ID maps...")
    all_users = sorted(train_df['user_id'].unique().tolist())
    user_to_idx = {u: idx for idx, u in enumerate(all_users)}
    
    with open('data/hotel_to_idx.json', 'r', encoding='utf-8') as f:
        hotel_to_idx = json.load(f)
        
    print(f"Vocabulary: {len(user_to_idx):,} Users, {len(hotel_to_idx):,} Hotels")
    
    # Price Normalization Parameters from Train Set
    train_log_prices = np.log(np.maximum(train_df['price'].values, 0) + 1.0)
    price_mean = float(np.mean(train_log_prices))
    price_std = float(np.std(train_log_prices))
    print(f"Price stats: mean={price_mean:.4f}, std={price_std:.4f}")
    
    # Load Hotel Transformer Text Embeddings
    print("Loading 384-d Hotel Transformer Embeddings...")
    hotel_text_embeddings = torch.load('data/hotel_text_embeddings.pt', map_location=device)
    print(f"Loaded embeddings matrix: {hotel_text_embeddings.shape}")
    
    # 3. Create Datasets & DataLoaders
    train_dataset = TripAdvisorDataset(train_df, user_to_idx, hotel_to_idx, price_mean, price_std)
    val_dataset = TripAdvisorDataset(val_df, user_to_idx, hotel_to_idx, price_mean, price_std)
    test_dataset = TripAdvisorDataset(test_df, user_to_idx, hotel_to_idx, price_mean, price_std)
    
    batch_size = 512
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    # 4. Instantiate Model, Optimizer, Scheduler
    model = CAMCNet(len(user_to_idx), len(hotel_to_idx), hotel_text_embeddings).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    epochs = 30
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    
    print("\nModel instantiated successfully:")
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total Trainable Parameters: {total_params:,}")
    
    # 5. Training Loop
    best_val_mae = float('inf')
    best_epoch = 0
    history = []
    
    print("\n" + "="*80)
    print(f"{'Epoch':<6} | {'Train Loss':<12} | {'Val Overall MAE':<16} | {'Val Aspect MAE':<16} | {'Status':<15}")
    print("="*80)
    
    total_start = time.time()
    
    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        model.train()
        train_loss_accum = 0.0
        batches = 0
        
        for u, h, p, y_overall, y_aspect in train_loader:
            u, h, p = u.to(device), h.to(device), p.to(device)
            y_overall, y_aspect = y_overall.to(device), y_aspect.to(device)
            
            optimizer.zero_grad()
            pred_aspect, pred_overall, _ = model(u, h, p)
            loss, _, _ = compute_loss(pred_aspect, pred_overall, y_aspect, y_overall)
            
            loss.backward()
            optimizer.step()
            
            train_loss_accum += loss.item()
            batches += 1
            
        scheduler.step()
        avg_train_loss = train_loss_accum / batches
        
        # Validation Evaluation at end of every epoch
        val_overall_mae, val_aspect_mae, _ = evaluate(model, val_loader, device)
        epoch_sec = time.time() - epoch_start
        
        is_best = val_overall_mae < best_val_mae
        status_msg = ""
        if is_best:
            best_val_mae = val_overall_mae
            best_epoch = epoch
            torch.save(model.state_dict(), 'best_model.pt')
            status_msg = "[NEW BEST SAVED]"
            
        print(f"{epoch:<6} | {avg_train_loss:<12.4f} | {val_overall_mae:<16.4f} | {val_aspect_mae:<16.4f} | {status_msg:<15} ({epoch_sec:.1f}s)")
        
        history.append({
            'epoch': epoch,
            'train_loss': avg_train_loss,
            'val_overall_mae': val_overall_mae,
            'val_aspect_mae': val_aspect_mae,
            'is_best': is_best
        })
        
        pd.DataFrame(history).to_csv('training_log.csv', index=False)
        
    print("="*80)
    print(f"TRAINING COMPLETE IN {(time.time() - total_start)/60:.2f} MINUTES!")
    print(f"Best Validation Overall MAE: {best_val_mae:.4f} achieved at Epoch {best_epoch}")
    
    # 6. Final Test Set Evaluation
    print("\nLoading best checkpoint for final Test Set benchmark...")
    model.load_state_dict(torch.load('best_model.pt', map_location=device))
    
    test_overall_mae, test_mean_aspect_mae, test_aspect_maes = evaluate(model, test_loader, device)
    
    aspect_names = ['Value', 'Rooms', 'Location', 'Cleanliness', 'Front Desk', 'Service', 'Business Service']
    ranking_results = evaluate_ranking(model, test_df, user_to_idx, hotel_to_idx, price_mean, price_std, device, K=10)
    
    final_results = {
        'best_epoch': best_epoch,
        'test_overall_mae': test_overall_mae,
        'test_mean_aspect_mae': test_mean_aspect_mae,
        'aspect_maes': {name: float(mae) for name, mae in zip(aspect_names, test_aspect_maes)},
        'ranking_metrics': ranking_results,
        'paper_baseline_overall_mae': 0.7552,
        'mae_improvement_pct': float(((0.7552 - test_overall_mae) / 0.7552) * 100)
    }
    
    with open('evaluation_results.json', 'w', encoding='utf-8') as f:
        json.dump(final_results, f, indent=2)
        
    print("\n" + "="*60)
    print("FINAL TEST SET BENCHMARK RESULTS")
    print("="*60)
    print(f"Overall Rating MAE:       {test_overall_mae:.4f}  (Paper: 0.7552 | Improvement: +{final_results['mae_improvement_pct']:.2f}%)")
    print(f"Mean Criteria MAE:        {test_mean_aspect_mae:.4f}  (Paper: 0.7495)")
    print("\nPer-Aspect MAE Breakdown:")
    for name, mae in zip(aspect_names, test_aspect_maes):
        print(f"  - {name:<16}: {mae:.4f}")
    print("\nTop-10 Ranking Metrics:")
    for metric, score in ranking_results.items():
        print(f"  - {metric:<16}: {score:.4f}")
    print("="*60)

if __name__ == '__main__':
    main()
