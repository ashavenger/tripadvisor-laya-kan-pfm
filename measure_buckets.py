import pandas as pd
import numpy as np

train_df = pd.read_parquet('data/train.parquet')
test_df = pd.read_parquet('data/test.parquet')

valid_train = train_df[train_df['overall_rating'] >= 1].copy()
valid_test = test_df[test_df['overall_rating'] >= 1].copy()

mu = valid_train['overall_rating'].mean()
lambda_i = 10.0
lambda_u = 10.0

# 1. Hotel bias with shrinkage
h_sum = valid_train.groupby('hotel_id')['overall_rating'].sum()
h_cnt = valid_train.groupby('hotel_id')['overall_rating'].count()
h_bias_series = (h_sum - h_cnt * mu) / (h_cnt + lambda_i)
hotel_biases = h_bias_series.to_dict()

valid_train['h_bias'] = valid_train['hotel_id'].map(hotel_biases).fillna(0.0)
valid_train['res'] = valid_train['overall_rating'] - mu - valid_train['h_bias']

# 2. User bias with shrinkage
u_sum = valid_train.groupby('user_id')['res'].sum()
u_cnt = valid_train.groupby('user_id')['res'].count()
u_bias_series = u_sum / (u_cnt + lambda_u)
user_biases = u_bias_series.to_dict()

# 3. Predict on test
valid_test['h_bias'] = valid_test['hotel_id'].map(hotel_biases).fillna(0.0)
valid_test['u_bias'] = valid_test['user_id'].map(user_biases).fillna(0.0)
valid_test['pred'] = np.clip(mu + valid_test['h_bias'] + valid_test['u_bias'], 1.0, 5.0)

train_user_counts = valid_train['user_id'].value_counts()
valid_test['train_count'] = valid_test['user_id'].map(train_user_counts).fillna(0)

def bucket(c):
    if c == 0: return '0'
    elif c == 1: return '1'
    elif c <= 4: return '2-4'
    else: return '5+'

valid_test['bucket'] = valid_test['train_count'].apply(bucket)

print(f"Global Mean mu: {mu:.4f}")
overall_mae = np.mean(np.abs(valid_test['overall_rating'] - valid_test['pred']))
print(f"Overall Test MAE (BellKor Shrinkage): {overall_mae:.4f}")
for b in ['0', '1', '2-4', '5+']:
    sub = valid_test[valid_test['bucket'] == b]
    mae = np.mean(np.abs(sub['overall_rating'] - sub['pred']))
    print(f"Bucket {b:>3} (N={len(sub):>5}): MAE = {mae:.4f}")
