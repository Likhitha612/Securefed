import pandas as pd
import re

print("✅ Loading extracted features...")
features = pd.read_csv("basic_features.csv")

print("✅ Loading PTB-XL labels...")
labels = pd.read_csv("ptbxl_database.csv")

# --- Extract numeric ecg_id from the features ---
# Check which column exists:
if 'ecg_id' in features.columns:
    # if ecg_id has strings like 00001_lr, clean it
    features['ecg_id'] = features['ecg_id'].astype(str).str.extract(r'(\d+)').astype(int)
elif 'filename' in features.columns:
    features['ecg_id'] = features['filename'].astype(str).str.extract(r'(\d+)').astype(int)
elif 'record_path' in features.columns:
    features['ecg_id'] = features['record_path'].astype(str).str.extract(r'(\d+)').astype(int)
else:
    raise ValueError("Could not find any column to extract ecg_id from in features!")

# make sure labels also int
labels['ecg_id'] = labels['ecg_id'].astype(int)

print("🔑 Merging on features[ecg_id] ↔ labels[ecg_id]")
print("📜 Using label column: scp_codes")

# merge
df = features.merge(labels[['ecg_id','scp_codes']], on="ecg_id", how="inner")

print(f"✅ Merged dataset shape: {df.shape}")
df.to_csv("merged_ptbxl.csv", index=False)
print("💾 Saved merged dataset to merged_ptbxl.csv")
