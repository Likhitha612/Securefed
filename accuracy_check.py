#!/usr/bin/env python3
"""
fedavg_task1.py
Simple FedAvg (PyTorch) over PTB-XL features.
Usage examples:
  python fedavg_task1.py --data merged_ptbxl.csv --num-clients 6 --rounds 5 --local-epochs 3 --max-samples 500
"""

import argparse
import os
import random
import sys
from collections import Counter

import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ---------------------------
# Model: small MLP for tabular features
# ---------------------------
class SimpleMLP(nn.Module):
    def __init__(self, n_in, n_hidden=128, n_out=5, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, n_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(n_hidden, n_hidden//2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(n_hidden//2, n_out),
        )
    def forward(self, x):
        return self.net(x)

# ---------------------------
# Helpers
# ---------------------------
def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def detect_label_column(df):
    # Prefer diagnostic_class / diagnostic_superclass; fallback to scp_codes
    for c in ["diagnostic_class", "diagnostic_superclass", "diagnostic", "label", "scp_codes"]:
        if c in df.columns:
            return c
    return None

def parse_scp_codes_field(val):
    # Try to extract first token name from scp_codes-like strings.
    if pd.isna(val):
        return None
    if isinstance(val, str):
        import ast
        try:
            # common pattern: "{'NORM': 1.0}" or "['NORM']" etc.
            parsed = ast.literal_eval(val)
            if isinstance(parsed, dict):
                keys = list(parsed.keys())
                return keys[0] if keys else None
            if isinstance(parsed, (list, tuple)) and len(parsed) > 0:
                return parsed[0]
        except Exception:
            # fallback: split by non-alnum
            import re
            parts = re.findall(r"[A-Z0-9_]{2,}", val)
            return parts[0] if parts else val.strip()
    return val

def get_feature_columns(df):
    # choose numeric columns excluding obviously-non-feature columns
    exclude = set(["ecg_id", "filename", "scp_codes", "diagnostic_class", "diagnostic_superclass", "diagnostic", "label"])
    cols = [c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]
    return cols

def partition_iid(X, y, num_clients):
    n = X.shape[0]
    idx = np.arange(n)
    np.random.shuffle(idx)
    splits = np.array_split(idx, num_clients)
    parts = []
    for s in splits:
        parts.append((X[s], y[s]))
    return parts

def train_local(model, X, y, device, epochs=3, batch_size=32, lr=1e-3):
    model.to(device)
    model.train()
    optim = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    dataset = TensorDataset(torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    for epoch in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optim.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optim.step()
    return model.state_dict()

def average_state_dicts(state_dicts):
    avg = {}
    for k in state_dicts[0].keys():
        # initialize with zeros
        avg[k] = torch.zeros_like(state_dicts[0][k])
        for sd in state_dicts:
            avg[k] += sd[k].float()
        avg[k] = (avg[k] / len(state_dicts)).type(state_dicts[0][k].dtype)
    return avg

def evaluate_model(model, X_test, y_test, device, label_encoder=None):
    model.to(device)
    model.eval()
    xb = torch.tensor(X_test, dtype=torch.float32).to(device)
    with torch.no_grad():
        logits = model(xb)
        preds = logits.argmax(dim=1).cpu().numpy()
    acc = (preds == y_test).mean()
    report = metrics.classification_report(y_test, preds, output_dict=True, zero_division=0)
    cm = metrics.confusion_matrix(y_test, preds)
    if label_encoder is not None:
        labels = label_encoder.inverse_transform(np.arange(len(label_encoder.classes_)))
    else:
        labels = None
    return acc, report, cm, preds, labels

# ---------------------------
# Main experiment
# ---------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="merged_ptbxl.csv", help="Merged features+labels CSV")
    parser.add_argument("--num-clients", type=int, default=6)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--local-epochs", type=int, default=3)
    parser.add_argument("--local-batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-samples", type=int, default=None, help="Limit samples for fast debug")
    parser.add_argument("--target-classes", nargs="+", default=["NORM","MI","STTC","CD","HYP"], help="Preferred classes to restrict to")
    parser.add_argument("--output", default="fedavg_task1_results", help="output prefix")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    if not os.path.exists(args.data):
        print("ERROR: data file not found:", args.data)
        sys.exit(1)

    df = pd.read_csv(args.data)
    print("Loaded dataset:", df.shape)

    label_col = detect_label_column(df)
    if label_col is None:
        print("No label column auto-detected. Ensure merged file contains labels (e.g. diagnostic_class or scp_codes).")
        sys.exit(1)
    print("Using label column:", label_col)

    # Build y values
    if label_col == "scp_codes":
        y_raw = df["scp_codes"].apply(parse_scp_codes_field)
    else:
        y_raw = df[label_col].astype(str)

    # Choose classes: prefer args.target_classes if present, else top-k
    counts = y_raw.value_counts()
    chosen = [c for c in args.target_classes if c in counts.index]
    if len(chosen) < len(args.target_classes):
        # fallback: top-k where k = len(args.target_classes)
        topk = list(counts.index[:len(args.target_classes)])
        for t in topk:
            if t not in chosen:
                chosen.append(t)
    chosen = chosen[:len(args.target_classes)]
    print("Selecting classes:", chosen)

    mask = y_raw.isin(chosen)
    df_sel = df[mask].copy()
    y_sel = y_raw[mask].copy()
    print("Selected rows:", df_sel.shape)

    if args.max_samples:
        df_sel = df_sel.sample(min(args.max_samples, len(df_sel)), random_state=args.seed)
        y_sel = y_sel.loc[df_sel.index]
        print("Subsampled to", df_sel.shape)

    # Features selection
    feature_cols = get_feature_columns(df_sel)
    if not feature_cols:
        print("No numeric feature columns detected. Please verify merged CSV.")
        sys.exit(1)
    print("Using feature cols (n={}): {}".format(len(feature_cols), feature_cols[:8]))

    X = df_sel[feature_cols].astype(float).values
    y = y_sel.values

    # Clean NaNs
    col_mean = np.nanmean(X, axis=0)
    inds = np.where(np.isnan(X))
    if len(inds[0])>0:
        X[inds] = np.take(col_mean, inds[1])

    # encode labels
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    print("Classes (encoded):", list(le.classes_))

    # train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y_enc, test_size=args.test_size, random_state=args.seed, stratify=y_enc)
    print("Train size:", X_train.shape, "Test size:", X_test.shape)

    # Standardize
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Partition IID among clients
    parts = partition_iid(X_train, y_train, args.num_clients)
    for i, (Xi, yi) in enumerate(parts):
        print(f"Client {i+1}: {Xi.shape[0]} samples, class dist: {Counter(yi)}")

    # initialize global model
    n_features = X_train.shape[1]
    n_classes = len(le.classes_)
    global_model = SimpleMLP(n_in=n_features, n_hidden=128, n_out=n_classes, dropout=0.2)
    global_state = global_model.state_dict()

    # FedAvg rounds
    for r in range(args.rounds):
        print(f"\n--- Round {r+1}/{args.rounds} ---")
        client_states = []
        for cid, (Xi, yi) in enumerate(parts):
            # load global state into client model
            client_model = SimpleMLP(n_in=n_features, n_hidden=128, n_out=n_classes)
            client_model.load_state_dict(global_state)
            # train locally
            sd = train_local(
                client_model, Xi, yi, device,
                epochs=args.local_epochs, batch_size=args.local_batch, lr=args.lr
            )
            client_states.append(sd)
            print(f"  client {cid+1} trained ({Xi.shape[0]} samples)")

        # aggregate
        global_state = average_state_dicts(client_states)
        global_model.load_state_dict(global_state)

        # evaluate global model on test
        acc, report, cm, preds, labels = evaluate_model(global_model, X_test, y_test, device, label_encoder=le)
        print(f"Round {r+1} test accuracy: {acc:.4f}")
    # final evaluation
    acc, report, cm, preds, labels = evaluate_model(global_model, X_test, y_test, device, label_encoder=le)
    print("\nFinal test accuracy:", acc)
    print("Classification report (summary):")
    print(metrics.classification_report(y_test, preds, target_names=le.classes_, zero_division=0))
    print("Confusion matrix shape:", cm.shape)
    # save model & artifacts
    os.makedirs(args.output, exist_ok=True)
    torch.save(global_model.state_dict(), os.path.join(args.output, "global_model.pt"))
    pd.DataFrame(report).to_csv(os.path.join(args.output, "classification_report.csv"))
    np.save(os.path.join(args.output, "confusion_matrix.npy"), cm)
    print("Saved results to folder:", args.output)

    # Optional plotting if matplotlib available
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
        sns.set(style="whitegrid")
        plt.figure(figsize=(8,6))
        # accuracy bar
        plt.title("Final Test Accuracy")
        plt.bar(["FedAvg"], [acc], color="tab:blue")
        plt.ylim(0,1)
        plt.ylabel("Accuracy")
        plt.savefig(os.path.join(args.output,"accuracy_bar.png"))
        plt.close()

        # confusion matrix heatmap
        plt.figure(figsize=(8,6))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=le.classes_, yticklabels=le.classes_)
        plt.xlabel("Predicted")
        plt.ylabel("True")
        plt.title("Confusion Matrix")
        plt.tight_layout()
        plt.savefig(os.path.join(args.output, "confusion_matrix.png"))
        plt.close()
        print("Saved plots (accuracy_bar.png, confusion_matrix.png)")
    except Exception as e:
        print("Plotting skipped (matplotlib/seaborn not available). Error:", e)

if __name__ == "__main__":
    main()
