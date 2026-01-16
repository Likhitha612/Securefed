import pandas as pd

features = pd.read_csv("all_features_cleaned.csv")
print(features.head())
print(features.columns.tolist())
