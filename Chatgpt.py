#!/usr/bin/env python3
"""
chatgpt_sim_pipeline_fullscale.py

Full-scale pipeline: simulate ChatGPT embeddings locally using sentence-transformers,
fuse with CNN+BiLSTM features, and run federated FedAvg training.

Usage:
    python chatgpt_sim_pipeline_fullscale.py --data-folder "C:\...ptb-xl-...-1.0.3" --max-samples 20000 --num-clients 8 --rounds 12 --local-epochs 6 --output results_chatgpt_full

Notes:
 - This script does NOT call OpenAI; embeddings are produced locally using a sentence-transformers model.
 - Full-scale on the entire PTB-XL may require substantial RAM / GPU time.
"""

import os
import argparse
import json
import random
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers

# Try to import wfdb (needed for raw PTB-XL signals)
try:
    import wfdb
except Exception:
    wfdb = None

# Sentence-transformers for local embedding simulation
from sentence_transformers import SentenceTransformer

# -------------------------
# Utilities
# -------------------------
def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

def parse_scp_codes_field(x):
    try:
        if pd.isna(x): return {}
        return eval(x) if isinstance(x, str) else x
    except Exception:
        return {}

def load_ptbxl_signals(data_folder, max_samples=None, target_superclasses=None, verbose=True):
    """
    Load PTB-XL raw signals using ptbxl_database.csv and scp_statements.csv.
    Returns:
        X_signals: numpy array (N, time, channels)
        y_labels: numpy array (N,) string labels (diagnostic_class)
    """
    if wfdb is None:
        raise RuntimeError("wfdb not installed. Install with: pip install wfdb")

    db_csv = os.path.join(data_folder, "ptbxl_database.csv")
    scp_csv = os.path.join(data_folder, "scp_statements.csv")
    if not os.path.exists(db_csv) or not os.path.exists(scp_csv):
        raise FileNotFoundError("ptbxl_database.csv or scp_statements.csv not found in data folder")

    df = pd.read_csv(db_csv)
    df['scp_codes'] = df['scp_codes'].apply(parse_scp_codes_field)
    scp_df = pd.read_csv(scp_csv, index_col=0)

    X_list, y_list = [], []
    for idx, row in df.iterrows():
        if max_samples is not None and len(X_list) >= max_samples:
            break
        filename = row.get('filename_lr') or row.get('filename')
        if not isinstance(filename, str):
            continue
        record_path = os.path.join(data_folder, filename)
        try:
            sig, _ = wfdb.rdsamp(record_path)
            sig = np.asarray(sig).T  # (channels, time)
            if sig.shape[0] < 12:
                continue
            sig = sig[:12, :]  # enforce 12 leads
            # find superclass label
            super_cls = None
            for code in row['scp_codes'].keys():
                if code in scp_df.index:
                    super_cls = scp_df.loc[code].diagnostic_class
                    if pd.notna(super_cls):
                        break
            if super_cls is None:
                continue
            X_list.append(sig.T)  # (time, channels)
            y_list.append(super_cls)
        except Exception as e:
            if verbose:
                print(f"[warn] skipping {record_path}: {e}")
            continue

    X = np.stack(X_list, axis=0).astype(np.float32)
    y = np.array(y_list)
    if verbose:
        print("Loaded signals:", X.shape, "Label dist:", Counter(y))
    if target_superclasses is not None:
        mask = np.isin(y, target_superclasses)
        X = X[mask]
        y = y[mask]
    return X, y

# -------------------------
# Text summarization of ECG signals (heuristic)
# -------------------------
def signal_to_text_summary(signal, leads=None):
    """
    Create a concise textual summary for a single ECG signal (time x channels).
    We'll compute per-lead stats and short descriptors.
    signal: (time, channels) numpy array
    returns: str
    """
    # signal shape (T, C)
    if leads is None:
        leads = [f"lead{idx+1}" for idx in range(signal.shape[1])]
    parts = []
    # global statistics
    mean_all = np.mean(signal)
    std_all = np.std(signal)
    max_all = np.max(signal)
    min_all = np.min(signal)
    parts.append(f"global mean {mean_all:.2f}, std {std_all:.2f}")
    # per-lead important stats (z-score of max)
    peak_locs = np.argmax(np.abs(signal), axis=0)
    for i in range(signal.shape[1]):
        lead = leads[i]
        a_mean = np.mean(signal[:, i])
        a_std = np.std(signal[:, i])
        a_max = np.max(signal[:, i])
        a_min = np.min(signal[:, i])
        # rough rhythm descriptor
        skew = float(np.mean((signal[:, i] - a_mean)**3)) / (a_std**3 + 1e-9)
        desc = "upright" if a_mean > 0 else "downward"
        parts.append(f"{lead} mean {a_mean:.2f}, std {a_std:.2f}, max {a_max:.2f}, min {a_min:.2f}, skew {skew:.2f}, {desc}")
        # only include first few leads to keep summary compact
        if i >= 3:
            break
    summary = ". ".join(parts)
    return summary

def batch_generate_text_summaries(X, lead_names=None, verbose=True):
    """
    X: (N, T, C)
    returns: list of N summary strings
    """
    summaries = []
    for i in range(X.shape[0]):
        summaries.append(signal_to_text_summary(X[i], leads=lead_names))
        if verbose and ((i+1) % 500 == 0):
            print(f"  generated {i+1}/{X.shape[0]} summaries")
    return summaries

# -------------------------
# Embedding model (local simulate ChatGPT)
# -------------------------
def build_sentence_transformer(model_name="sentence-transformers/all-mpnet-base-v2"):
    print("Loading sentence-transformers model:", model_name)
    model = SentenceTransformer(model_name)
    return model

def embed_texts_in_batches(model, texts, batch_size=128, verbose=True):
    """
    model: SentenceTransformer
    texts: list of strings
    returns: numpy array (N, dim)
    """
    embeddings = model.encode(texts, batch_size=batch_size, show_progress_bar=verbose)
    return np.asarray(embeddings, dtype=np.float32)

# -------------------------
# Keras model builder (CNN + BiLSTM + emb fusion)
# -------------------------
def build_cnn_bilstm_fusion(time_steps, channels, emb_dim=None, n_classes=5, dropout=0.4):
    sig_in = layers.Input(shape=(time_steps, channels), name="signal_input")
    x = layers.Permute((2,1))(sig_in)  # (batch, channels, time)
    x = layers.Conv1D(64, kernel_size=7, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPool1D(2)(x)
    x = layers.Conv1D(128, kernel_size=5, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPool1D(2)(x)
    x = layers.Permute((2,1))(x)  # (batch, time', features)
    x = layers.Bidirectional(layers.LSTM(128, return_sequences=True))(x)
    x = layers.Bidirectional(layers.LSTM(64, return_sequences=False))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout)(x)  # (batch, features)
    if emb_dim is not None and emb_dim > 0:
        emb_in = layers.Input(shape=(emb_dim,), name="emb_input")
        e = layers.BatchNormalization()(emb_in)
        e = layers.Dense(max(32, emb_dim//4), activation='relu')(e)
        e = layers.Dropout(0.3)(e)
        c = layers.Concatenate()([x, e])
        fc = layers.Dense(128, activation='relu')(c)
        fc = layers.BatchNormalization()(fc)
        fc = layers.Dropout(0.4)(fc)
        out = layers.Dense(n_classes, activation='softmax')(fc)
        model = models.Model(inputs=[sig_in, emb_in], outputs=out)
    else:
        fc = layers.Dense(128, activation='relu')(x)
        fc = layers.BatchNormalization()(fc)
        fc = layers.Dropout(0.4)(fc)
        out = layers.Dense(n_classes, activation='softmax')(fc)
        model = models.Model(inputs=sig_in, outputs=out)
    return model

def compile_model_tf(model, lr=1e-4):
    opt = optimizers.Adam(learning_rate=lr)
    model.compile(optimizer=opt, loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

# -------------------------
# Federated helpers (FedAvg simulation)
# -------------------------
def get_weights(model):
    return model.get_weights()

def set_weights(model, weights):
    model.set_weights(weights)

def average_weights(weight_list, weights=None):
    if weights is None:
        weights = [1.0] * len(weight_list)
    weights = np.array(weights, dtype=np.float32)
    weights = weights / (weights.sum() + 1e-12)
    avg = []
    for layer_idx in range(len(weight_list[0])):
        stacked = np.stack([w[layer_idx].astype(np.float32) * weights[i] for i, w in enumerate(weight_list)], axis=0)
        avg_layer = np.sum(stacked, axis=0)
        avg.append(avg_layer)
    return avg

# -------------------------
# Training local (Keras)
# -------------------------
def train_local_keras(model_builder, initial_weights, X_local, y_local, X_local_emb=None,
                      epochs=5, batch_size=64, lr=1e-4, class_weight=None, verbose=0, patience=8):
    model = model_builder()
    set_weights(model, initial_weights)
    compile_model_tf(model, lr=lr)
    cb = [callbacks.EarlyStopping(monitor='val_loss', patience=patience, restore_best_weights=True, verbose=0)]
    if X_local_emb is not None:
        hist = model.fit([X_local, X_local_emb], y_local, validation_split=0.1,
                         epochs=epochs, batch_size=batch_size, class_weight=class_weight,
                         callbacks=cb, verbose=verbose)
    else:
        hist = model.fit(X_local, y_local, validation_split=0.1,
                         epochs=epochs, batch_size=batch_size, class_weight=class_weight,
                         callbacks=cb, verbose=verbose)
    trained_weights = get_weights(model)
    return trained_weights, hist

def evaluate_keras(model_builder, weights, X_test, y_test, X_test_emb=None, batch_size=128):
    model = model_builder()
    set_weights(model, weights)
    compile_model_tf(model, lr=1e-4)
    if X_test_emb is not None:
        results = model.evaluate([X_test, X_test_emb], y_test, batch_size=batch_size, verbose=0)
        preds = model.predict([X_test, X_test_emb], batch_size=batch_size, verbose=0)
    else:
        results = model.evaluate(X_test, y_test, batch_size=batch_size, verbose=0)
        preds = model.predict(X_test, batch_size=batch_size, verbose=0)
    loss, acc = results[0], results[1]
    y_pred = np.argmax(preds, axis=1)
    return loss, acc, y_pred

# -------------------------
# Main
# -------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-folder", required=True, help="PTB-XL dataset folder")
    parser.add_argument("--max-samples", type=int, default=None, help="Max samples (default: all)")
    parser.add_argument("--num-clients", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--local-epochs", type=int, default=6)
    parser.add_argument("--local-batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--emb-model", type=str, default="sentence-transformers/all-mpnet-base-v2",
                        help="SentenceTransformer model name")
    parser.add_argument("--pca-dim", type=int, default=0, help="If >0, reduce embeddings via PCA")
    parser.add_argument("--output", type=str, default="chatgpt_sim_results")
    parser.add_argument("--verbose", type=int, default=1)
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    seed_everything(args.seed)

    # ---- load signals + labels ----
    print("Loading PTB-XL signals (this may take a while for full dataset)...")
    X_signals, y_labels = load_ptbxl_signals(args.data_folder, max_samples=args.max_samples, verbose=True)
    # X_signals: (N, T, C)
    print("Signals loaded:", X_signals.shape)
    # encode labels
    le = LabelEncoder()
    y_enc = le.fit_transform(y_labels)
    class_names = le.classes_
    print("Classes:", class_names)

    # ---- generate textual summaries ----
    print("Generating textual summaries for all signals (this may be slow)...")
    texts = batch_generate_text_summaries(X_signals, verbose=(args.verbose>0))
    # ---- load embedding model ----
    embed_model = build_sentence_transformer(model_name=args.emb_model)
    # ---- embed summaries in batches ----
    print("Embedding summaries (this may take long; model will use CPU/GPU automatic)...")
    X_emb = embed_texts_in_batches(embed_model, texts, batch_size=128, verbose=(args.verbose>0))
    print("Embeddings shape:", X_emb.shape)
    # optional PCA
    if args.pca_dim and args.pca_dim > 0 and args.pca_dim < X_emb.shape[1]:
        print("Applying PCA to reduce embedding dim to", args.pca_dim)
        pca = PCA(n_components=args.pca_dim, random_state=args.seed)
        X_emb = pca.fit_transform(X_emb)
        print("Embeddings reduced:", X_emb.shape)
    # scale embeddings
    emb_scaler = StandardScaler()
    X_emb = emb_scaler.fit_transform(X_emb)

    # ---- train/test split (aligned) ----
    X_tr_sig, X_te_sig, X_tr_emb, X_te_emb, y_tr, y_te = train_test_split(
        X_signals, X_emb, y_enc, test_size=0.2, stratify=y_enc, random_state=args.seed
    )
    print("Train/test shapes:", X_tr_sig.shape, X_te_sig.shape, X_tr_emb.shape)
    # compute class weights
    cw = compute_class_weight(class_weight='balanced', classes=np.unique(y_tr), y=y_tr)
    class_weight = {i: float(cw[i]) for i in range(len(cw))}
    print("Class weights:", class_weight)

    # ---- partition IID among clients (for federated simulation) ----
    n_train = X_tr_sig.shape[0]
    idx = np.arange(n_train)
    rng = np.random.RandomState(args.seed)
    rng.shuffle(idx)
    splits = np.array_split(idx, args.num_clients)
    partitions = []
    for s in splits:
        partitions.append((X_tr_sig[s], X_tr_emb[s], y_tr[s]))

    # ---- model builder ----
    time_steps = X_tr_sig.shape[1]
    channels = X_tr_sig.shape[2]
    emb_dim = X_tr_emb.shape[1]
    n_classes = len(class_names)
    def model_builder():
        return build_cnn_bilstm_fusion(time_steps, channels, emb_dim=emb_dim, n_classes=n_classes, dropout=0.4)

    # initialize global model
    global_model = model_builder()
    compile_model_tf(global_model, lr=args.lr)
    global_weights = get_weights(global_model)

    round_stats = []
    # federated rounds
    for r in range(args.rounds):
        print(f"\n--- Federated Round {r+1}/{args.rounds} ---")
        client_weights = []
        client_sizes = []
        for cid, (Xc_sig, Xc_emb, yc) in enumerate(partitions):
            print(f" Client {cid+1}: {Xc_sig.shape[0]} samples")
            # train locally
            w_trained, hist = train_local_keras(
                model_builder, global_weights, Xc_sig, yc, X_local_emb=Xc_emb,
                epochs=args.local_epochs, batch_size=args.local_batch, lr=args.lr,
                class_weight=class_weight, verbose=0, patience=6
            )
            client_weights.append(w_trained)
            client_sizes.append(Xc_sig.shape[0])
        # aggregate (weighted)
        global_weights = average_weights(client_weights, weights=client_sizes)
        # evaluate global
        loss, acc, y_pred = evaluate_keras(model_builder, global_weights, X_te_sig, y_te, X_test_emb=X_te_emb, batch_size=128)
        print(f" Round {r+1} global test acc: {acc:.4f}, loss: {loss:.4f}")
        round_stats.append({"round": r+1, "acc": float(acc), "loss": float(loss)})

    # final evaluation and save
    final_model = model_builder()
    set_weights(final_model, global_weights)
    compile_model_tf(final_model, lr=args.lr)
    preds_proba = final_model.predict([X_te_sig, X_te_emb], batch_size=128)
    y_pred = np.argmax(preds_proba, axis=1)
    acc_final = accuracy_score(y_te, y_pred)
    f1_macro = f1_score(y_te, y_pred, average='macro')
    class_report = classification_report(y_te, y_pred, target_names=class_names, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_te, y_pred)
    print("\n=== Final Results ===")
    print("Accuracy:", acc_final, "F1 (macro):", f1_macro)
    print(pd.DataFrame(class_report).transpose().loc[:, ["precision","recall","f1-score","support"]])

    # save artifacts
    final_model.save(os.path.join(args.output, "final_model.h5"))
    pd.DataFrame(cm).to_csv(os.path.join(args.output, "confusion_matrix.csv"), index=False)
    pd.DataFrame(class_report).to_csv(os.path.join(args.output, "classification_report.csv"))
    with open(os.path.join(args.output, "results.json"), "w") as f:
        json.dump({
            "accuracy": float(acc_final),
            "f1_macro": float(f1_macro),
            "class_report": class_report,
            "round_stats": round_stats,
            "params": vars(args)
        }, f, indent=2)
    print("Saved results to", args.output)
    print("Done.")

if __name__ == "__main__":
    main()
