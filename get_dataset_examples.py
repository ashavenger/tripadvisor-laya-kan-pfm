import pandas as pd

df = pd.read_parquet('data/train_temporal.parquet')
valid = df[df['overall_rating'] >= 1.0]

h_stats = valid.groupby('hotel_id')['overall_rating'].agg(['mean', 'count'])
h_good = h_stats[(h_stats['mean'] >= 4.5) & (h_stats['count'] >= 30)]

anomalies = valid[(valid['hotel_id'].isin(h_good.index)) & (valid['overall_rating'] == 1.0) & (valid['review_text'].str.len() > 150)]

for i, (_, row) in enumerate(anomalies.head(3).iterrows(), 1):
    hid = row['hotel_id']
    uid = row['user_id']
    h_mean = h_good.loc[hid, 'mean']
    h_count = h_good.loc[hid, 'count']
    text = row['review_text']
    print("=" * 80)
    print(f"EXAMPLE {i}:")
    print(f"Hotel ID: {hid} | Historical Average Rating: {h_mean:.2f} stars (from {h_count} total reviews)")
    print(f"User ID:  {uid}")
    print(f"Ratings:  Overall={row['overall_rating']} | Value={row['value_rating']} | Cleanliness={row['cleanliness_rating']} | Service={row['service_rating']}")
    print(f"Date:     {row['date']}")
    print(f"Review Text:\n{text[:600]}")
