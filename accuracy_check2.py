import os
import numpy as np
import pandas as pd
import wfdb
from collections import Counter
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

# -----------------------------
# 1. Load PTB-XL dataset
# -----------------------------
def load_ptbxl(data_folder, n_samples=5000):
    """Load PTB-XL signals and map labels into 5 superclasses."""
    print("🔄 Loading PTB-XL raw signals and labels...")

    # ✅ Correct: load the actual CSV files, not the folder
    df = pd.read_csv(os.path.join(data_folder, "ptbxl_database.csv"))
    df['scp_codes'] = df['scp_codes'].apply(lambda x: eval(x))  # string -> dict

    # Load SCP grouping file
    scp_df = pd.read_csv(os.path.join(data_folder, "scp_statements.csv"), index_col=0)

    X, y = [], []
    for i, row in df.iterrows():
        if len(X) >= n_samples:
            break
        # Load ECG signal (downsampled version)
        signal, _ = wfdb.rdsamp(os.path.join(data_folder, row["filename_lr"]))
        signal = signal.T  # shape (12, 1000) = (leads, time)
        X.append(signal)

        # Map to superclass
        labels = row["scp_codes"]
        super_class = None
        for code in labels.keys():
            if code in scp_df.index:
                super_class = scp_df.loc[code].diagnostic_class
                if pd.notna(super_class):
                    break
        if super_class is None:
            continue
        y.append(super_class)

    X = np.array(X)
    y = np.array(y)

    print(f"✅ Raw data loaded: {X.shape}, {y.shape}")
    print("📊 Superclass distribution:", Counter(y))
    return X, y


# -----------------------------
# 2. Build CNN model
# -----------------------------
def build_cnn(input_shape, n_classes):
    model = models.Sequential()
    model.add(layers.Conv1D(64, kernel_size=7, strides=2, activation='relu', padding='same', input_shape=input_shape))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling1D(pool_size=2))

    model.add(layers.Conv1D(128, kernel_size=5, activation='relu', padding='same'))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling1D(pool_size=2))

    model.add(layers.Conv1D(256, kernel_size=3, activation='relu', padding='same'))
    model.add(layers.BatchNormalization())
    model.add(layers.GlobalAveragePooling1D())

    model.add(layers.Dense(256, activation='relu'))
    model.add(layers.Dropout(0.5))
    model.add(layers.Dense(n_classes, activation='softmax'))

    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model


# -----------------------------
# 3. Main pipeline
# -----------------------------
def main():
    # ✅ Point to where your dataset CSV files are located
    data_folder = r"C:\Users\kavur\OneDrive\Desktop\ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"

    X, y = load_ptbxl(data_folder, n_samples=5000)  # Start small (5000). Increase later.

    # Transpose to (time, channels) -> CNN expects this
    # Currently X shape: (N, 12, 1000)
    X = np.transpose(X, (0, 2, 1))  # -> (N, 1000, 12)

    # Encode labels
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    n_classes = len(le.classes_)

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.2, stratify=y_enc, random_state=42
    )

    # Build model
    model = build_cnn((X_train.shape[1], X_train.shape[2]), n_classes)
    model.summary()

    # Callbacks
    es = callbacks.EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True)
    mc = callbacks.ModelCheckpoint("best_cnn.h5", monitor='val_loss', save_best_only=True)

    # Train
    history = model.fit(
        X_train, y_train,
        validation_split=0.1,
        epochs=50,
        batch_size=64,
        callbacks=[es, mc],
        verbose=1
    )

    # Evaluate
    y_pred_proba = model.predict(X_test)
    y_pred = np.argmax(y_pred_proba, axis=1)

    acc = accuracy_score(y_test, y_pred)
    print(f"✅ Final Test Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred, target_names=le.classes_))
    print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))


if __name__ == "__main__":
    main()


