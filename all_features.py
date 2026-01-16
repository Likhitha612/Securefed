import pandas as pd

# Load your features file
features = pd.read_csv("all_features_cleaned.csv")

# Load PTB-XL database file (this contains ecg_id, filename_lr, filename_hr etc.)
db = pd.read_csv("ptbxl_database.csv")

print("Loaded features shape:", features.shape)
print("Loaded database shape:", db.shape)

# --- Decide which column to merge on ---
if 'filename_lr' in features.columns:
    merged = features.merge(db[['ecg_id', 'filename_lr']], on='filename_lr', how='left')

elif 'filename_hr' in features.columns:
    merged = features.merge(db[['ecg_id', 'filename_hr']], on='filename_hr', how='left')

else:
    raise ValueError(
        "Could not find filename_lr or filename_hr in your features file. "
        "Add one of them so we can merge with ecg_id."
    )

# Save new file
merged.to_csv("all_features_cleaned_with_id.csv", index=False)
print("Added ecg_id. Saved as all_features_cleaned_with_id.csv")
print("New shape:", merged.shape)
print("First rows:")
print(merged.head())
