import json
import time
import torch
import torch.nn.functional as F
import pandas as pd
from transformers import AutoTokenizer, AutoModel

def encode_all_hotels_tokens():
    print("Loading train_temporal.parquet to aggregate hotel texts strictly from historical data...")
    train_df = pd.read_parquet('data/train_temporal.parquet')

    with open('data/hotel_to_idx.json', 'r', encoding='utf-8') as f:
        hotel_to_idx = json.load(f)

    num_hotels = len(hotel_to_idx) + 1 # +1 for index 0 / unknown
    print(f"Total hotels in dictionary: {len(hotel_to_idx)} (Index space: {num_hotels})")

    # Aggregate representative text strictly from historical training reviews
    hotel_texts = {}
    for hid, g in train_df.groupby('hotel_id'):
        h_revs = g['review_text'].dropna().tolist()
        combined = " ".join([r[:200] for r in h_revs[:3]]) if h_revs else "Hotel lodging accommodation."
        hotel_texts[hid] = combined

    default_desc = "Hotel lodging accommodation in destination city with guest rooms and standard hotel amenities."

    print("Loading transformer: sentence-transformers/all-MiniLM-L6-v2...")
    model_name = 'sentence-transformers/all-MiniLM-L6-v2'
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()

    num_patches = 8
    hotel_tokens = torch.zeros(num_hotels, num_patches, 384, dtype=torch.float32)

    # Order texts by their index in hotel_to_idx
    ordered_indices = []
    ordered_texts = []
    for hid, idx in hotel_to_idx.items():
        ordered_indices.append(idx)
        ordered_texts.append(hotel_texts.get(hid, default_desc))

    # Add unknown hotel at index 0
    ordered_indices.append(0)
    ordered_texts.append(default_desc)

    batch_size = 64
    start_time = time.time()
    print(f"Encoding {len(ordered_texts)} hotel texts into {num_patches} semantic tokens each...")

    for i in range(0, len(ordered_texts), batch_size):
        batch_t = ordered_texts[i:i + batch_size]
        batch_idx = ordered_indices[i:i + batch_size]

        encoded = tokenizer(batch_t, padding=True, truncation=True, max_length=64, return_tensors='pt')
        with torch.no_grad():
            out = model(**encoded)
            hidden = out.last_hidden_state # [B, L, 384]
            # Pool along sequence length into num_patches
            pooled = F.adaptive_avg_pool1d(hidden.transpose(1, 2), num_patches).transpose(1, 2) # [B, 8, 384]
            pooled_norm = F.normalize(pooled, p=2, dim=-1)

            for b, h_idx in enumerate(batch_idx):
                hotel_tokens[h_idx] = pooled_norm[b]

    total_time = time.time() - start_time
    print(f"Encoding complete in {total_time:.2f}s! Final tensor shape: {hotel_tokens.shape}")
    torch.save(hotel_tokens, 'data/hotel_tokens_temporal.pt')
    print("Saved to data/hotel_tokens_temporal.pt successfully (Zero temporal leakage).")

if __name__ == '__main__':
    encode_all_hotels_tokens()
