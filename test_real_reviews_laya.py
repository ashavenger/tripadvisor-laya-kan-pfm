import laya
import numpy as np
import pandas as pd

test_df = pd.read_parquet('data/test_temporal.parquet')
sample = test_df.sample(10, random_state=42).reset_index(drop=True)

agent = laya.Agent()
question = {
    'rating': {
        'type': 'choice',
        'instructions': 'Based on this hotel review, what star rating did the traveler give for this stay?',
        'criteria': ['1 star', '2 stars', '3 stars', '4 stars', '5 stars']
    }
}

states = [{'review': str(r)} for r in sample['review_text']]
preds = agent.predict_batch(states, question, max_len=256)

star_keys = ['1 star', '2 stars', '3 stars', '4 stars', '5 stars']
star_values = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

print("=" * 80)
print(f"{'Idx':<5}{'True Star':<12}{'Pred EV':<12}{'Pred Probabilities (1*..5*)':<40}{'Error':<10}")
print("=" * 80)

errors = []
for i, res in enumerate(preds):
    true_star = float(sample.iloc[i]['overall_rating'])
    p_dist = res['answers']['rating']['probabilities']
    probs = np.array([float(p_dist.get(k, 0.0)) for k in star_keys])
    pred_ev = float(np.sum(probs * star_values))
    err = abs(true_star - pred_ev)
    errors.append(err)
    p_str = " ".join([f"{p:.2f}" for p in probs])
    print(f"{i+1:<5}{true_star:<12.1f}{pred_ev:<12.2f}{p_str:<40}{err:<10.4f}")

print("=" * 80)
print(f"Mean Absolute Error (Direct Review Text -> Rating): {np.mean(errors):.4f} stars")
