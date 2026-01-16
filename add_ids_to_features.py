import pandas as pd

# Load your features matrix
features = pd.read_csv("combined_features.csv")
print("✅ Loaded features matrix with shape:", features.shape)

# Load the database that contains the IDs
labels_df = pd.read_csv("ptbxl_database.csv")

# Select only the ecg_id column from ptbxl_database
# Adjust the number of rows to match your features file
ecg_ids = labels_df["ecg_id"].iloc[:len(features)].astype(str)

# Insert the ecg_id column at the beginning of features
features.insert(0, "ecg_id", ecg_ids)

# Save the new file
features.to_csv("combined_features_with_ids.csv", index=False)
print("✅ Saved combined_features_with_ids.csv with shape:", features.shape)
print("🔎 Sample:")
print(features.head())
