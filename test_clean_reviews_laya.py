import sys
sys.stdout.reconfigure(encoding='utf-8')
import laya
import numpy as np
import pandas as pd

test_df = pd.read_parquet('data/test_temporal.parquet')

# Filter for clean, uncorrupted, real reviews (> 100 characters, no showReview, ascii only)
clean_mask = (
    (~test_df['review_text'].str.contains('showReview', na=False)) &
    (test_df['review_text'].str.len() >= 100)
)
clean_df = test_df[clean_mask].sample(15, random_state=42).reset_index(drop=True)

agent = laya.Agent()
question = {
    'rating': {
        'type': 'choice',
        'instructions': 'Based on this hotel review, what star rating (1 to 5 stars) did the traveler give for this stay?',
        'criteria': ['1 star', '2 stars', '3 stars', '4 stars', '5 stars']
    }
}

states = [{'review': str(r)} for r in clean_df['review_text']]
preds = agent.predict_batch(states, question, max_len=256)

star_keys = ['1 star', '2 stars', '3 stars', '4 stars', '5 stars']
star_values = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

print("=" * 90)
print("  CLEAN, UNCORRUPTED TRIPADVISOR REVIEWS EVALUATED WITH LAYA (ModernBERT)")
print("=" * 90)
print(f"{'Idx':<5}{'True Star':<12}{'Pred EV':<12}{'Pred Probabilities (1*..5*)':<35}{'Error':<10}{'Status':<15}")
print("-" * 90)

errors = []
for i, res in enumerate(preds):
    true_star = float(clean_df.iloc[i]['overall_rating'])
    p_dist = res['answers']['rating']['probabilities']
    probs = np.array([float(p_dist.get(k, 0.0)) for k in star_keys])
    pred_ev = float(np.sum(probs * star_values))
    err = abs(true_star - pred_ev)
    errors.append(err)
    p_str = " ".join([f"{p:.2f}" for p in probs])
    status = "EXACT (<=0.2)" if err <= 0.20 else ("PASSED (<=0.5)" if err <= 0.50 else f"Err={err:.2f}")
    print(f"{i+1:<5}{true_star:<12.1f}{pred_ev:<12.2f}{p_str:<35}{err:<10.4f}{status:<15}")

errors = np.array(errors)
print("=" * 90)
print(f"Mean Absolute Error (MAE):     {np.mean(errors):.4f} stars")
print(f"Median Absolute Error (MedAE): {np.median(errors):.4f} stars")
print(f"Normalized MAE (NMAE):         {np.mean(errors)/4.0:.4f}")
print(f"Exact Matches (<= 0.20):       {np.mean(errors <= 0.20)*100:.1f}%")
print(f"Within <= 0.50 Stars:          {np.mean(errors <= 0.50)*100:.1f}%")
print("=" * 90)
