import json
import time
import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModel

def encode_all_hotels():
    print("Loading dataset to aggregate hotel text profiles...")
    df = pd.read_parquet('data/train.parquet')
    
    # Get all unique hotels from train, val, and test
    val_df = pd.read_parquet('data/val.parquet')
    test_df = pd.read_parquet('data/test.parquet')
    all_hotels = sorted(list(set(df['hotel_id'].unique()) | set(val_df['hotel_id'].unique()) | set(test_df['hotel_id'].unique())))
    print(f"Total unique hotels across all splits: {len(all_hotels):,}")
    
    # Save hotel ID to index mapping
    hotel_to_idx = {hid: idx for idx, hid in enumerate(all_hotels)}
    with open('data/hotel_to_idx.json', 'w', encoding='utf-8') as f:
        json.dump(hotel_to_idx, f, indent=2)
        
    # Aggregate hotel description / review excerpts per hotel (up to 3 reviews, truncated to 256 tokens)
    print("Aggregating representative review text per hotel...")
    hotel_texts = {}
    for hid in all_hotels:
        # Get reviews for this hotel
        h_reviews = df[df['hotel_id'] == hid]['review_text'].dropna().tolist()
        if not h_reviews:
            h_reviews = val_df[val_df['hotel_id'] == hid]['review_text'].dropna().tolist()
        if not h_reviews:
            h_reviews = test_df[test_df['hotel_id'] == hid]['review_text'].dropna().tolist()
            
        combined_text = " ".join([r[:300] for r in h_reviews[:3]]) if h_reviews else "Hotel lodging accommodation."
        hotel_texts[hid] = combined_text

    print(f"Loading transformer model: sentence-transformers/all-MiniLM-L6-v2...")
    model_name = 'sentence-transformers/all-MiniLM-L6-v2'
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()
    
    print("Encoding 1,850 hotels in batches of 64...")
    hotel_embeddings = torch.zeros(len(all_hotels), 384)
    batch_size = 64
    
    start_time = time.time()
    ordered_texts = [hotel_texts[hid] for hid in all_hotels]
    
    for i in range(0, len(ordered_texts), batch_size):
        batch_texts = ordered_texts[i:i + batch_size]
        encoded_inputs = tokenizer(batch_texts, padding=True, truncation=True, max_length=128, return_tensors='pt')
        
        with torch.no_grad():
            outputs = model(**encoded_inputs)
            # Mean pooling with attention mask
            token_embeddings = outputs.last_hidden_state
            attention_mask = encoded_inputs['attention_mask'].unsqueeze(-1).expand(token_embeddings.size()).float()
            sum_embeddings = torch.sum(token_embeddings * attention_mask, 1)
            sum_mask = torch.clamp(attention_mask.sum(1), min=1e-9)
            mean_pooled = sum_embeddings / sum_mask
            # Normalize embeddings
            normalized = torch.nn.functional.normalize(mean_pooled, p=2, dim=1)
            hotel_embeddings[i:i + batch_size] = normalized
            
    total_time = time.time() - start_time
    print(f"Encoding complete in {total_time:.2f} seconds! Matrix shape: {hotel_embeddings.shape}")
    
    torch.save(hotel_embeddings, 'data/hotel_text_embeddings.pt')
    print("Saved embeddings to data/hotel_text_embeddings.pt successfully!")

if __name__ == '__main__':
    encode_all_hotels()
