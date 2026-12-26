import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

def parse_full_dataset():
    print("Reading 00040-00000001.dat (ratings)...")
    ratings_records = []
    
    with open('00040-00000001.dat', 'r', encoding='utf-8', errors='ignore') as f:
        header = f.readline().strip()
        for idx, line in enumerate(f, 1):
            parts = line.strip().split(',')
            # The last 8 items are ALWAYS the ratings:
            # Overall, Value, Rooms, Location_r, Cleanliness, Front_Desk, Service, Business
            ratings = [int(p.strip()) for p in parts[-8:]]
            
            # The remaining items at the beginning are: Hotel ID, User ID, Price..., Location...
            meta = parts[:-8]
            hotel_id = meta[0].strip()
            user_id = meta[1].strip()
            
            # Location is the last item of meta
            location = meta[-1].strip()
            
            # The price parts are everything between user_id and location
            price_str = "".join(meta[2:-1]).replace('$', '').replace(',', '').strip()
            try:
                price = int(price_str) if price_str else -1
            except ValueError:
                price = -1
                
            ratings_records.append({
                'hotel_id': hotel_id,
                'user_id': user_id,
                'price': price,
                'location': location,
                'overall_rating': ratings[0],
                'value_rating': ratings[1],
                'rooms_rating': ratings[2],
                'location_rating': ratings[3],
                'cleanliness_rating': ratings[4],
                'front_desk_rating': ratings[5],
                'service_rating': ratings[6],
                'business_rating': ratings[7]
            })

    print(f"Total ratings parsed: {len(ratings_records):,}")
    
    # Read review texts
    print("Reading review texts (files 2, 3, 4)...")
    text_records = []
    for fn in ['00040-00000002.dat', '00040-00000003.dat', '00040-00000004.dat']:
        with open(fn, 'r', encoding='utf-8', errors='ignore') as f:
            f.readline() # header
            for line in f:
                parts = line.strip().split(',', 3)
                if len(parts) == 4:
                    text_records.append({
                        'date': parts[2].strip(),
                        'review_text': parts[3].strip()
                    })
                elif len(parts) == 3:
                    text_records.append({
                        'date': parts[2].strip(),
                        'review_text': ''
                    })
                else:
                    text_records.append({
                        'date': '',
                        'review_text': ''
                    })

    print(f"Total review texts parsed: {len(text_records):,}")
    assert len(ratings_records) == len(text_records), f"Mismatch: {len(ratings_records)} vs {len(text_records)}"
    
    # Merge ratings and texts
    df_ratings = pd.DataFrame(ratings_records)
    df_texts = pd.DataFrame(text_records)
    df = pd.concat([df_ratings, df_texts], axis=1)
    
    return df

def split_and_save(df, seed=42):
    os.makedirs('data', exist_ok=True)
    
    print("\nSplitting into Train (80%), Val (10%), Test (10%) with seed=", seed)
    train_df, temp_df = train_test_split(df, test_size=0.20, random_state=seed, shuffle=True)
    val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=seed, shuffle=True)
    
    print(f"Train set: {len(train_df):,} samples ({len(train_df)/len(df)*100:.1f}%)")
    print(f"Val set:   {len(val_df):,} samples ({len(val_df)/len(df)*100:.1f}%)")
    print(f"Test set:  {len(test_df):,} samples ({len(test_df)/len(df)*100:.1f}%)")
    
    print("\nSaving parquet files...")
    train_df.to_parquet('data/train.parquet', index=False)
    val_df.to_parquet('data/val.parquet', index=False)
    test_df.to_parquet('data/test.parquet', index=False)
    
    summary = {
        'total_samples': len(df),
        'train_samples': len(train_df),
        'val_samples': len(val_df),
        'test_samples': len(test_df),
        'random_seed': seed,
        'unique_users_total': int(df['user_id'].nunique()),
        'unique_hotels_total': int(df['hotel_id'].nunique()),
        'train_users': int(train_df['user_id'].nunique()),
        'train_hotels': int(train_df['hotel_id'].nunique()),
        'test_users': int(test_df['user_id'].nunique()),
        'test_hotels': int(test_df['hotel_id'].nunique()),
        'missing_counts': {
            col: int((df[col] == -1).sum()) 
            for col in ['overall_rating', 'value_rating', 'rooms_rating', 'location_rating', 
                        'cleanliness_rating', 'front_desk_rating', 'service_rating', 'business_rating']
        }
    }
    
    with open('data/split_summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
        
    print("Summary saved to data/split_summary.json")
    print("Done!")

if __name__ == '__main__':
    df = parse_full_dataset()
    split_and_save(df)
