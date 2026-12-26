"""
benchmark_chained_backpropagation.py
====================================
Rigorous benchmarking of chained backpropagation & optimization architectures:
1. Baseline Winner: Standalone PCGrad (Projecting Conflicting Gradients)
2. Chain A: Simultaneous PC-SAM (Conflict-Free Sharpness-Aware Minimization)
3. Chain B: Staged Curriculum Chain (PCGrad Phase 1 -> SAM Phase 2)
4. Chain C: Triple-Chained PC-SAM-Sophia (PCGrad + SAM + Hessian Curvature Clipping)

Strict zero-leakage held-out temporal evaluation on TripAdvisor PrefLib 00040.
"""

import os
import sys
import json
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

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

from run_unified_inhsm_recommender import (
    compute_continuous_median,
    KANLinear,
    PairwiseFactorizationMachine,
    ContextualPersonaGenerator,
    UnifiedINHSMRecommender,
    UnifiedINHSMDataset
)


# ==============================================================================
# 1. CHAINED OPTIMIZATION ENGINES
# ==============================================================================

def project_conflicting_gradients(task_losses, model, optimizer):
    """
    Computes analytical gradients per task and applies PCGrad orthogonal projection.
    Returns: 1D consensus gradient tensor.
    """
    params = [p for p in model.parameters() if p.requires_grad]
    task_grads = []

    for i, loss in enumerate(task_losses):
        optimizer.zero_grad()
        loss.backward(retain_graph=(i < len(task_losses) - 1))
        flat_grad = []
        for p in params:
            if p.grad is not None:
                flat_grad.append(p.grad.flatten().clone())
            else:
                flat_grad.append(torch.zeros(p.numel(), device=p.device))
        task_grads.append(torch.cat(flat_grad))

    num_tasks = len(task_grads)
    projected = [g.clone() for g in task_grads]
    indices = list(range(num_tasks))
    np.random.shuffle(indices)

    for i in indices:
        for j in indices:
            if i != j:
                dot = torch.dot(projected[i], task_grads[j])
                if dot < 0:
                    norm_sq = torch.dot(task_grads[j], task_grads[j]) + 1e-12
                    projected[i] -= (dot / norm_sq) * task_grads[j]

    return torch.stack(projected).sum(dim=0)


class SimultaneousPCSAMOptimizer:
    """
    Chain A: Simultaneous PC-SAM.
    Combines Conflict-Free Multi-Task Projection (PCGrad) with Sharpness-Aware Adversarial Perturbation (SAM).
    1. g_clean = PCGrad(task_losses(w))
    2. w_adv = w + rho * g_clean / ||g_clean||
    3. g_robust = PCGrad(task_losses(w_adv))
    4. w = w - lr * g_robust (AdamW step)
    """
    def __init__(self, model, optimizer, rho=0.03):
        self.model = model
        self.optimizer = optimizer
        self.rho = rho
        self.saved_state = {}

    def zero_grad(self):
        self.optimizer.zero_grad()

    def step(self, loss_fn, batch_data, device):
        params = [p for p in self.model.parameters() if p.requires_grad]

        # Step 1: Forward & PCGrad at current weights
        self.optimizer.zero_grad()
        task_losses_1 = loss_fn(self.model, batch_data, device)
        g_clean = project_conflicting_gradients(task_losses_1, self.model, self.optimizer)

        # Step 2: Perturb to worst-case neighbor along conflict-free direction
        g_norm = g_clean.norm() + 1e-12
        scale = self.rho / g_norm

        offset = 0
        for p in params:
            n = p.numel()
            self.saved_state[p] = p.data.clone()
            e_p = g_clean[offset:offset+n].view_as(p) * scale
            p.data.add_(e_p)
            offset += n

        # Step 3: Forward & PCGrad at perturbed weights
        self.optimizer.zero_grad()
        task_losses_2 = loss_fn(self.model, batch_data, device)
        g_robust = project_conflicting_gradients(task_losses_2, self.model, self.optimizer)

        # Step 4: Restore weights
        for p in params:
            p.data.copy_(self.saved_state[p])
        self.saved_state.clear()

        # Step 5: Assign robust gradient and step base optimizer
        offset = 0
        self.optimizer.zero_grad()
        for p in params:
            n = p.numel()
            p.grad = g_robust[offset:offset+n].view_as(p).clone()
            offset += n

        torch.nn.utils.clip_grad_norm_(params, 1.0)
        self.optimizer.step()
        
        # Return scalar loss for tracking
        return sum(l.item() for l in task_losses_1)


class SophiaCurvatureOptimizer(torch.optim.Optimizer):
    """Sophia-H diagonal curvature optimizer with Hessian clipping."""
    def __init__(self, params, lr=1e-3, betas=(0.96, 0.99), rho=0.04, weight_decay=1e-4, gamma=1e-2):
        defaults = dict(lr=lr, betas=betas, rho=rho, weight_decay=weight_decay, gamma=gamma)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            lr = group['lr']
            beta1, beta2 = group['betas']
            rho = group['rho']
            gamma = group['gamma']
            wd = group['weight_decay']

            for p in group['params']:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]

                if len(state) == 0:
                    state['step'] = 0
                    state['exp_avg'] = torch.zeros_like(p.data)
                    state['hessian'] = torch.zeros_like(p.data)

                state['step'] += 1
                exp_avg = state['exp_avg']
                hess = state['hessian']

                p.data.mul_(1.0 - lr * wd)
                exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                diag_h = grad.abs()
                hess.mul_(beta2).add_(diag_h, alpha=1.0 - beta2)

                denom = torch.clamp(hess, min=gamma)
                clipped_step = torch.clamp(exp_avg / denom, -rho, rho)
                p.data.add_(clipped_step, alpha=-lr)


# ==============================================================================
# 2. TASK LOSS FUNCTION
# ==============================================================================
bce_loss_fn = nn.BCEWithLogitsLoss()

def compute_multi_task_losses(model, batch, device):
    (h_idx, price, h_asp, hist_f, hist_m, c_idx, p_feat, t_feat, cf_sig,
     y_cont, y_cls, y_mask, y_disaster, asp_cls, asp_mask) = [b.to(device) for b in batch]

    out = model(h_idx, price, h_asp, hist_f, hist_m, c_idx, p_feat, t_feat, cf_sig, training=True)

    # Task 1: Hurdle Gate
    l_hurdle = bce_loss_fn(out['hurdle_logit'].squeeze(-1), y_disaster)

    # Task 2: 5-Star Class Probabilities
    l_cls = 1.5 * F.nll_loss(torch.log(torch.clamp(out['probs_5'], min=1e-7)), y_cls)

    # Task 3: Continuous EV L1 Regression
    l_mae = 0.5 * F.l1_loss(out['pred_ev'], y_cont)

    # Task 4: 7 Aspect Multi-Criteria Supervision
    asp_flat = out['aspect_logits'].view(-1, 5)
    asp_cls_flat = asp_cls.view(-1)
    asp_mask_flat = asp_mask.view(-1)
    if asp_mask_flat.sum() > 0:
        l_asp = 0.3 * ((F.cross_entropy(asp_flat, asp_cls_flat, reduction='none') * asp_mask_flat).sum() / asp_mask_flat.sum())
    else:
        l_asp = torch.tensor(0.0, device=device)

    return [l_hurdle, l_cls, l_mae, l_asp]


# ==============================================================================
# 3. BENCHMARK SUITE
# ==============================================================================
def run_chained_benchmark(train_samples=10000, epochs=6, batch_size=256, lr=1e-3):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("\n" + "=" * 90)
    print("  CHAINED BACKPROPAGATION BENCHMARK (4 PIPELINES)")
    print(f"  Samples={train_samples:,}, Epochs={epochs}, BatchSize={batch_size}, Device={device}")
    print("=" * 90)

    # 1. Load Data
    t0 = time.time()
    train_df = pd.read_parquet('data/train_temporal.parquet')
    test_df = pd.read_parquet('data/test_temporal.parquet')

    with open('data/hotel_to_idx.json', 'r') as f:
        hotel_to_idx = json.load(f)
    num_hotels = len(hotel_to_idx) + 1

    hotel_tokens = torch.load('data/hotel_tokens_temporal.pt', map_location='cpu', weights_only=True)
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
    city_to_idx = {c: i for i, c in enumerate(cities)}
    num_cities = len(city_to_idx)
    city_median_prices = train_df.groupby('location')['price'].median().to_dict()

    valid_p = np.maximum(train_df['price'].values, 0)
    price_mean = float(np.mean(np.log(valid_p + 1.0)))
    price_std = float(np.std(np.log(valid_p + 1.0)))

    aspect_cols = ['value_rating', 'rooms_rating', 'location_rating', 
                   'cleanliness_rating', 'front_desk_rating', 'service_rating', 'business_rating']
    hotel_aspect_means = np.full((num_hotels, 7), 3.5, dtype=np.float32)
    h_groups = train_df.groupby('hotel_id')
    for hid, grp in h_groups:
        idx = hotel_to_idx.get(str(hid), 0)
        if idx > 0:
            asp_v = grp[aspect_cols].replace(-1.0, np.nan).mean().values
            asp_v = np.nan_to_num(asp_v, nan=3.5)
            hotel_aspect_means[idx] = asp_v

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

    # Natural training sample preserving base rate
    train_subset = train_df[train_df['overall_rating'] >= 1.0].sample(n=min(train_samples, len(train_df)), random_state=42).reset_index(drop=True)
    train_ds = UnifiedINHSMDataset(
        train_subset, hotel_to_idx, city_to_idx, city_median_prices,
        price_mean, price_std, hotel_aspect_means, user_history_dict,
        inhsm_matrix, hotel_mu_padded
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)

    # Natural Test Set (2,500 samples)
    natural_sample = test_df.sample(n=2500, random_state=42).reset_index(drop=True)
    natural_ds = UnifiedINHSMDataset(
        natural_sample, hotel_to_idx, city_to_idx, city_median_prices,
        price_mean, price_std, hotel_aspect_means, user_history_dict,
        inhsm_matrix, hotel_mu_padded
    )
    natural_loader = DataLoader(natural_ds, batch_size=batch_size, shuffle=False)

    # Balanced Test Set (1,000 samples)
    test_star_dfs = []
    for star in [1.0, 2.0, 3.0, 4.0, 5.0]:
        sdf = test_df[test_df['overall_rating'] == star]
        test_star_dfs.append(sdf.sample(n=min(200, len(sdf)), random_state=42))
    balanced_test_df = pd.concat(test_star_dfs).sample(frac=1.0, random_state=42).reset_index(drop=True)
    balanced_test_ds = UnifiedINHSMDataset(
        balanced_test_df, hotel_to_idx, city_to_idx, city_median_prices,
        price_mean, price_std, hotel_aspect_means, user_history_dict,
        inhsm_matrix, hotel_mu_padded
    )
    balanced_test_loader = DataLoader(balanced_test_ds, batch_size=batch_size, shuffle=False)

    pipelines = [
        "Baseline: Standalone PCGrad",
        "Chain A: Simultaneous PC-SAM",
        "Chain B: Staged Curriculum (PCGrad->SAM)",
        "Chain C: Triple-Chained PC-SAM-Sophia"
    ]
    results = {}

    for pipe in pipelines:
        print("\n" + "-" * 75)
        print(f"  OPTIMIZATION PIPELINE: {pipe.upper()}")
        print("-" * 75)
        seed_everything(42)

        model = UnifiedINHSMRecommender(
            num_hotels=num_hotels,
            num_cities=num_cities,
            hotel_tokens_tensor=hotel_tokens,
            inhsm_topk_indices=topk_indices_padded,
            inhsm_topk_weights=topk_weights_padded,
            hidden_dim=64,
            subspace_dim=16
        ).to(device)

        base_opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

        if pipe == "Chain A: Simultaneous PC-SAM":
            pc_sam = SimultaneousPCSAMOptimizer(model, base_opt, rho=0.03)
        elif pipe == "Chain C: Triple-Chained PC-SAM-Sophia":
            sophia_opt = SophiaCurvatureOptimizer(model.parameters(), lr=lr, weight_decay=1e-4)
            pc_sam_sophia = SimultaneousPCSAMOptimizer(model, sophia_opt, rho=0.03)

        t_start = time.time()
        for epoch in range(1, epochs + 1):
            model.train()
            total_loss = 0.0
            n_batches = 0

            for batch in train_loader:
                if pipe == "Baseline: Standalone PCGrad":
                    base_opt.zero_grad()
                    task_losses = compute_multi_task_losses(model, batch, device)
                    g_clean = project_conflicting_gradients(task_losses, model, base_opt)
                    offset = 0
                    base_opt.zero_grad()
                    for p in model.parameters():
                        if p.requires_grad:
                            n = p.numel()
                            p.grad = g_clean[offset:offset+n].view_as(p).clone()
                            offset += n
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    base_opt.step()
                    total_loss += sum(l.item() for l in task_losses)

                elif pipe == "Chain A: Simultaneous PC-SAM":
                    l_val = pc_sam.step(compute_multi_task_losses, batch, device)
                    total_loss += l_val

                elif pipe == "Chain B: Staged Curriculum (PCGrad->SAM)":
                    if epoch <= 3:
                        # Phase 1: PCGrad Conflict-Free Alignment
                        base_opt.zero_grad()
                        task_losses = compute_multi_task_losses(model, batch, device)
                        g_clean = project_conflicting_gradients(task_losses, model, base_opt)
                        offset = 0
                        base_opt.zero_grad()
                        for p in model.parameters():
                            if p.requires_grad:
                                n = p.numel()
                                p.grad = g_clean[offset:offset+n].view_as(p).clone()
                                offset += n
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        base_opt.step()
                        total_loss += sum(l.item() for l in task_losses)
                    else:
                        # Phase 2: SAM Flat-Valley Minimization
                        base_opt.zero_grad()
                        (h_idx, price, h_asp, hist_f, hist_m, c_idx, p_feat, t_feat, cf_sig,
                         y_cont, y_cls, y_mask, y_disaster, asp_cls, asp_mask) = [b.to(device) for b in batch]
                        out1 = model(h_idx, price, h_asp, hist_f, hist_m, c_idx, p_feat, t_feat, cf_sig, training=True)
                        l1 = bce_loss_fn(out1['hurdle_logit'].squeeze(-1), y_disaster) + \
                             1.5 * F.nll_loss(torch.log(torch.clamp(out1['probs_5'], min=1e-7)), y_cls) + \
                             0.5 * F.l1_loss(out1['pred_ev'], y_cont)
                        l1.backward()

                        # Perturb
                        grad_norm = torch.norm(torch.stack([p.grad.norm(p=2) for p in model.parameters() if p.requires_grad and p.grad is not None]), p=2)
                        scale = 0.03 / (grad_norm + 1e-12)
                        old_w = {}
                        for p in model.parameters():
                            if p.requires_grad and p.grad is not None:
                                old_w[p] = p.data.clone()
                                p.data.add_(p.grad * scale)

                        # Eval at perturbed
                        base_opt.zero_grad()
                        out2 = model(h_idx, price, h_asp, hist_f, hist_m, c_idx, p_feat, t_feat, cf_sig, training=True)
                        l2 = bce_loss_fn(out2['hurdle_logit'].squeeze(-1), y_disaster) + \
                             1.5 * F.nll_loss(torch.log(torch.clamp(out2['probs_5'], min=1e-7)), y_cls) + \
                             0.5 * F.l1_loss(out2['pred_ev'], y_cont)
                        l2.backward()

                        for p in model.parameters():
                            if p.requires_grad and p in old_w:
                                p.data.copy_(old_w[p])

                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        base_opt.step()
                        total_loss += l1.item()

                elif pipe == "Chain C: Triple-Chained PC-SAM-Sophia":
                    l_val = pc_sam_sophia.step(compute_multi_task_losses, batch, device)
                    total_loss += l_val

                n_batches += 1

            avg_loss = total_loss / max(n_batches, 1)
            print(f"Epoch {epoch:02d}/{epochs:02d} - Training Loss: {avg_loss:.4f}")

        t_elapsed = time.time() - t_start

        # Evaluate on Natural Test Set
        model.eval()
        nat_preds_med = []
        nat_trues = []
        with torch.no_grad():
            for batch in natural_loader:
                (h_idx, price, h_asp, hist_f, hist_m, c_idx, p_feat, t_feat, cf_sig,
                 y_cont, y_cls, y_mask, y_disaster, asp_cls, asp_mask) = [b.to(device) for b in batch]
                out = model(h_idx, price, h_asp, hist_f, hist_m, c_idx, p_feat, t_feat, cf_sig, training=False)
                nat_preds_med.extend(out['pred_med'].cpu().numpy())
                nat_trues.extend(y_cont.cpu().numpy())

        nat_preds_med = np.array(nat_preds_med)
        nat_trues = np.array(nat_trues)
        nat_mae = float(np.mean(np.abs(nat_preds_med - nat_trues)))
        nat_nmae = float(nat_mae / 4.0)
        nat_medae = float(np.median(np.abs(nat_preds_med - nat_trues)))
        nat_rmse = float(np.sqrt(np.mean((nat_preds_med - nat_trues) ** 2)))
        nat_within1 = float(np.mean(np.abs(nat_preds_med - nat_trues) <= 1.0) * 100)

        # Evaluate on Balanced Test Set
        bal_preds_med = []
        bal_trues = []
        with torch.no_grad():
            for batch in balanced_test_loader:
                (h_idx, price, h_asp, hist_f, hist_m, c_idx, p_feat, t_feat, cf_sig,
                 y_cont, y_cls, y_mask, y_disaster, asp_cls, asp_mask) = [b.to(device) for b in batch]
                out = model(h_idx, price, h_asp, hist_f, hist_m, c_idx, p_feat, t_feat, cf_sig, training=False)
                bal_preds_med.extend(out['pred_med'].cpu().numpy())
                bal_trues.extend(y_cont.cpu().numpy())

        bal_preds_med = np.array(bal_preds_med)
        bal_trues = np.array(bal_trues)
        bal_mae = float(np.mean(np.abs(bal_preds_med - bal_trues)))
        bal_nmae = float(bal_mae / 4.0)

        results[pipe] = {
            'train_time': t_elapsed,
            'final_train_loss': avg_loss,
            'nat_mae': nat_mae,
            'nat_nmae': nat_nmae,
            'nat_medae': nat_medae,
            'nat_rmse': nat_rmse,
            'nat_within1': nat_within1,
            'bal_mae': bal_mae,
            'bal_nmae': bal_nmae,
            'sample_preds': nat_preds_med[:10],
            'sample_trues': nat_trues[:10]
        }
        print(f"[{pipe}] Results -> Nat MAE: {nat_mae:.4f} | NMAE: {nat_nmae:.4f} | MedAE: {nat_medae:.4f} | Within ±1★: {nat_within1:.1f}%")

    # ==============================================================================
    # 4. FINAL COMPARATIVE REPORT
    # ==============================================================================
    print("\n" + "=" * 90)
    print("  FINAL COMPARISON: 4 CHAINED OPTIMIZATION ARCHITECTURES")
    print("=" * 90)
    print(f"{'Chained Pipeline':<36}{'Train Time':<12}{'NMAE (<=0.20)':<16}{'Nat MAE':<12}{'Nat MedAE':<12}{'Within ±1★':<12}")
    print("-" * 90)
    for p, r in results.items():
        print(f"{p:<36}{r['train_time']:<12.1f}{r['nat_nmae']:<16.4f}{r['nat_mae']:<12.4f}{r['nat_medae']:<12.4f}{r['nat_within1']:<12.1f}%")

    # Pick the winner
    winner = min(results.keys(), key=lambda k: results[k]['nat_mae'])
    w_res = results[winner]
    print("\n" + "=" * 90)
    print(f"  WINNER: {winner.upper()}")
    print(f"  NMAE = {w_res['nat_nmae']:.4f} | MAE = {w_res['nat_mae']:.4f} | MedAE = {w_res['nat_medae']:.4f} | Within ±1★ = {w_res['nat_within1']:.2f}%")
    print("=" * 90)

    # 10-Sample Inspection Audit for the Winner
    print(f"\n10-Sample Inspection Audit for {winner}:")
    print(f"{'Idx':<4}{'True Rating':<14}{'Predicted Rating':<20}{'Absolute Error':<15}")
    print("-" * 55)
    for i in range(10):
        t_val = w_res['sample_trues'][i]
        p_val = w_res['sample_preds'][i]
        err = abs(t_val - p_val)
        print(f"{i+1:<4}{t_val:<14.1f}{p_val:<20.2f}{err:<15.2f}")
    print("=" * 90)

if __name__ == "__main__":
    run_chained_benchmark()
