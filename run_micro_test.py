import os
import sys
import json
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Import modular components from train_ordinal_camc
from train_ordinal_camc import (
    OrdinalTripAdvisorDataset,
    M2TOrdinalNet,
    ClassWeightedMaskedLoss,
    compute_class_weights,
    seed_everything
)

if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

def run_micro_test():
    seed_everything(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("======================================================================")
    print(f"  M2T-OrdinalNet Local Micro-Run (Hardware: {device})")
    print("======================================================================")

    # 1. Load Parquet Data
    print("Loading data...")
    train_df = pd.read_parquet('data/train.parquet')
    test_df = pd.read_parquet('data/test.parquet')

    # Subsample 2,500 diverse training samples and 100 test samples
    # Ensure all 1..5 star ratings are represented in the mini train set
    train_mini = train_df.groupby('overall_rating', group_keys=False).apply(
        lambda g: g.sample(min(len(g), 500), random_state=42)
    ).sample(2500, random_state=42).reset_index(drop=True)

    test_mini = test_df.groupby('overall_rating', group_keys=False).apply(
        lambda g: g.sample(min(len(g), 20), random_state=42)
    ).sample(100, random_state=42).reset_index(drop=True)

    print(f"Mini-train set: {len(train_mini)} samples | Rating distribution: {dict(train_mini['overall_rating'].value_counts())}")
    print(f"Mini-test set:  {len(test_mini)} samples  | Rating distribution: {dict(test_mini['overall_rating'].value_counts())}")

    # Vocabularies
    all_users = pd.concat([train_df['user_id'], test_df['user_id']]).unique()
    user_to_idx = {u: i + 1 for i, u in enumerate(all_users)}
    num_users = len(user_to_idx) + 1

    with open('data/hotel_to_idx.json', 'r') as f:
        hotel_to_idx = json.load(f)
    num_hotels = len(hotel_to_idx) + 1

    hotel_text_emb = torch.load('data/hotel_text_embeddings.pt', map_location='cpu', weights_only=True)

    # Price stats from full train set
    log_train_prices = np.log(np.maximum(train_df['price'].values, 0) + 1.0)
    price_mean = float(np.mean(log_train_prices))
    price_std = float(np.std(log_train_prices))

    # Class weights from mini-train set
    class_weights = compute_class_weights(train_mini).to(device)
    print(f"Class weights (1..5 stars): {class_weights.cpu().numpy().round(3)}")

    # Dataloaders
    train_ds = OrdinalTripAdvisorDataset(train_mini, user_to_idx, hotel_to_idx, price_mean, price_std)
    test_ds = OrdinalTripAdvisorDataset(test_mini, user_to_idx, hotel_to_idx, price_mean, price_std)

    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=100, shuffle=False)

    # Instantiate Model
    model = M2TOrdinalNet(num_users=num_users, num_hotels=num_hotels, hotel_text_embeddings=hotel_text_emb).to(device)
    criterion = ClassWeightedMaskedLoss(class_weights=class_weights, lambda_aspect=0.5, lambda_ev=0.5)

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=5, eta_min=1e-4)

    # Train for 5 epochs
    print("\n--- Training Micro-Run (5 Epochs) ---")
    start_time = time.time()
    for epoch in range(1, 6):
        model.train()
        total_loss, ce_o, ce_a, ev_o = 0.0, 0.0, 0.0, 0.0
        n_b = 0
        for batch in train_loader:
            u, h, p, y_o_cont, y_o_cls, o_mask, y_a_cont, y_a_cls, a_mask = [b.to(device) for b in batch]
            optimizer.zero_grad()
            preds = model(u, h, p, a_mask)
            loss_dict = criterion(preds, y_o_cont, y_o_cls, o_mask, y_a_cont, y_a_cls, a_mask)
            loss = loss_dict['total_loss']
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            ce_o += loss_dict['ce_overall']
            ce_a += loss_dict['ce_aspect']
            ev_o += loss_dict['ev_overall']
            n_b += 1

        scheduler.step()
        print(f"Epoch {epoch}/5 | Loss: {total_loss/n_b:.4f} | Overall CE: {ce_o/n_b:.3f} | Aspect CE: {ce_a/n_b:.3f} | Overall MAE: {ev_o/n_b:.3f}")

    train_dur = time.time() - start_time
    print(f"Micro-run completed in {train_dur:.2f} seconds.")

    # Evaluate on 100 Test Samples
    print("\n--- Evaluating on 100 Test Samples ---")
    model.eval()
    with torch.no_grad():
        for batch in test_loader:
            u, h, p, y_o_cont, y_o_cls, o_mask, y_a_cont, y_a_cls, a_mask = [b.to(device) for b in batch]
            preds = model(u, h, p, a_mask)

            pred_ev_overall = preds['overall_ev'].cpu().numpy()
            pred_ev_aspect = preds['aspect_ev'].cpu().numpy() # [100, 7]
            attn_weights = preds['alpha'].cpu().numpy()        # [100, 7]

            true_o = y_o_cont.cpu().numpy()
            o_valid = (o_mask.cpu().numpy() == 1.0)
            true_a = y_a_cont.cpu().numpy()
            a_valid = (a_mask.cpu().numpy() == 1.0)

            # Test metrics
            overall_mae = np.mean(np.abs(pred_ev_overall[o_valid] - true_o[o_valid]))
            overall_rmse = np.sqrt(np.mean((pred_ev_overall[o_valid] - true_o[o_valid]) ** 2))

            aspect_names = ['Value', 'Rooms', 'Location', 'Cleanliness', 'FrontDesk', 'Service', 'Business']
            asp_maes = []
            for k in range(7):
                mask_k = a_valid[:, k]
                if mask_k.sum() > 0:
                    asp_maes.append(np.mean(np.abs(pred_ev_aspect[mask_k, k] - true_a[mask_k, k])))
                else:
                    asp_maes.append(0.0)

            print(f"Test Overall MAE on 100 samples:  {overall_mae:.4f}")
            print(f"Test Overall RMSE on 100 samples: {overall_rmse:.4f}")
            print(f"Mean Aspect MAE:                  {np.mean(asp_maes):.4f}")
            for name, m in zip(aspect_names, asp_maes):
                print(f"  - {name:<12}: MAE = {m:.4f}")

    # Select 16 Diverse Test Samples to display
    print("\n" + "="*95)
    print(f"{'#':<3} | {'User ID':<15} | {'Hotel ID':<15} | {'True Ov':<7} | {'Pred Ov':<7} | {'Err':<6} | {'Top Valued Aspect':<18} | {'Attn':<6}")
    print("="*95)

    # Pick samples across different true star ratings
    chosen_indices = []
    for star in [1.0, 2.0, 3.0, 4.0, 5.0]:
        star_idxs = np.where(true_o == star)[0]
        chosen_indices.extend(star_idxs[:3])
    # fill up to 16
    for i in range(len(true_o)):
        if i not in chosen_indices:
            chosen_indices.append(i)
        if len(chosen_indices) == 16:
            break

    aspect_cols = ['val', 'room', 'loc', 'cln', 'desk', 'srv', 'biz']

    for row_num, idx in enumerate(chosen_indices, 1):
        uid = test_mini.iloc[idx]['user_id'][:15]
        hid = test_mini.iloc[idx]['hotel_id'][:15]
        t_o = true_o[idx]
        p_o = pred_ev_overall[idx]
        err = abs(t_o - p_o)
        
        top_aspect_idx = np.argmax(attn_weights[idx])
        top_aspect_name = aspect_names[top_aspect_idx]
        top_aspect_attn = attn_weights[idx, top_aspect_idx]
        
        print(f"{row_num:<3} | {uid:<15} | {hid:<15} | {t_o:<7.1f} | {p_o:<7.2f} | {err:<6.2f} | {top_aspect_name:<18} | {top_aspect_attn:<6.3f}")

    # Detailed Aspect Imputation inspection on 4 reviews with missing aspects
    print("\n" + "="*95)
    print("  ASPECT-LEVEL DETAIL & MISSING ASPECT IMPUTATION (4 Selected Samples)")
    print("="*95)
    
    # Find samples that had missing aspects (-1)
    missing_samples = [i for i in chosen_indices if (true_a[i] == -1.0).any()][:4]
    for sample_i in missing_samples:
        t_o = true_o[sample_i]
        p_o = pred_ev_overall[sample_i]
        print(f"\nSample #{sample_i+1} | Hotel: {test_mini.iloc[sample_i]['hotel_id']} | Overall: True={t_o:.0f} vs Pred={p_o:.2f}")
        print(f"{'Aspect':<15} | {'Ground Truth':<15} | {'Predicted Star':<15} | {'Attention Alpha':<15}")
        print("-" * 65)
        for k in range(7):
            t_k_str = f"{true_a[sample_i, k]:.0f}" if true_a[sample_i, k] != -1.0 else "MISSING (-1)"
            p_k_str = f"{pred_ev_aspect[sample_i, k]:.2f}"
            alpha_str = f"{attn_weights[sample_i, k]:.3f}"
            imputed_tag = " <-- [Imputed]" if true_a[sample_i, k] == -1.0 else ""
            print(f"{aspect_names[k]:<15} | {t_k_str:<15} | {p_k_str:<15}{imputed_tag} | {alpha_str:<15}")

if __name__ == '__main__':
    run_micro_test()
