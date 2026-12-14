# -*- coding: utf-8 -*-
"""
Created on Sun Dec 13 19:27:09 2026

@author: Abdallah Divker
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Input, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping


# ============================================================
# 1. Configuration
# ============================================================

RANDOM_STATE = 42
N_PCA_COMPONENTS = 50
N_CLUSTERS = 20                 # UMIST contains 20 identities
EPOCHS = 150
BATCH_SIZE = 16

DATA_PATH = Path("data/processed/umist_split.npz")
BASELINE_MODEL_PATH = Path("models/umist_ann_v2.keras")
ENHANCED_MODEL_PATH = Path("models/umist_ann_v2_kmeans_enhanced.keras")
RESULTS_DIR = Path("results/kmeans_ann_enhancement")

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
ENHANCED_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. Load the existing train/validation/test split
# ============================================================

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Could not find {DATA_PATH}. Run this script from the project root."
    )

split_data = np.load(DATA_PATH)

required_keys = ["X_train", "X_val", "X_test", "y_train", "y_val", "y_test"]
missing_keys = [key for key in required_keys if key not in split_data]

if missing_keys:
    raise KeyError(f"Missing keys in split file: {missing_keys}")

# Flatten images if the saved arrays are image-shaped.
X_train = split_data["X_train"].reshape(len(split_data["X_train"]), -1).astype(np.float32)
X_val = split_data["X_val"].reshape(len(split_data["X_val"]), -1).astype(np.float32)
X_test = split_data["X_test"].reshape(len(split_data["X_test"]), -1).astype(np.float32)

y_train = split_data["y_train"].astype(np.int32).ravel()
y_val = split_data["y_val"].astype(np.int32).ravel()
y_test = split_data["y_test"].astype(np.int32).ravel()

# The saved split should already be normalized. Normalize only if values
# indicate that the arrays are still on the 0-255 pixel scale.
if X_train.max() > 1.0:
    X_train /= 255.0
    X_val /= 255.0
    X_test /= 255.0

print("Loaded dataset split")
print("=" * 55)
print("Training:", X_train.shape, y_train.shape)
print("Validation:", X_val.shape, y_val.shape)
print("Testing:", X_test.shape, y_test.shape)
print("Pixel range:", float(X_train.min()), "to", float(X_train.max()))


# ============================================================
# 3. Fit PCA using training data only
# ============================================================

pca = PCA(
    n_components=N_PCA_COMPONENTS,
    random_state=RANDOM_STATE
)

X_train_pca = pca.fit_transform(X_train)
X_val_pca = pca.transform(X_val)
X_test_pca = pca.transform(X_test)

print("\nPCA")
print("=" * 55)
print("Training PCA shape:", X_train_pca.shape)
print("Validation PCA shape:", X_val_pca.shape)
print("Testing PCA shape:", X_test_pca.shape)
print(
    "Explained variance retained:",
    f"{pca.explained_variance_ratio_.sum():.4f}"
)


# ============================================================
# 4. Fit K-Means using training PCA features only
# ============================================================

kmeans = KMeans(
    n_clusters=N_CLUSTERS,
    random_state=RANDOM_STATE,
    n_init=10
)

kmeans.fit(X_train_pca)

# Distances to every centroid: shape (number of images, N_CLUSTERS).
# transform() uses the centroids learned from the training set.
train_distances = kmeans.transform(X_train_pca)
val_distances = kmeans.transform(X_val_pca)
test_distances = kmeans.transform(X_test_pca)

print("\nK-Means")
print("=" * 55)
print("Number of clusters:", N_CLUSTERS)
print("Training distance features:", train_distances.shape)
print("Validation distance features:", val_distances.shape)
print("Testing distance features:", test_distances.shape)


# ============================================================
# 5. Standardize centroid-distance features
# ============================================================

# Fit the scaler on training distances only to avoid data leakage.
distance_scaler = StandardScaler()

train_distances_scaled = distance_scaler.fit_transform(train_distances)
val_distances_scaled = distance_scaler.transform(val_distances)
test_distances_scaled = distance_scaler.transform(test_distances)

# Append the standardized cluster-distance features to original pixels.
X_train_enhanced = np.concatenate(
    [X_train, train_distances_scaled], axis=1
).astype(np.float32)

X_val_enhanced = np.concatenate(
    [X_val, val_distances_scaled], axis=1
).astype(np.float32)

X_test_enhanced = np.concatenate(
    [X_test, test_distances_scaled], axis=1
).astype(np.float32)

print("\nEnhanced feature shapes")
print("=" * 55)
print("Original features:", X_train.shape[1])
print("Added centroid-distance features:", N_CLUSTERS)
print("Enhanced features:", X_train_enhanced.shape[1])
print("Training:", X_train_enhanced.shape)
print("Validation:", X_val_enhanced.shape)
print("Testing:", X_test_enhanced.shape)


# ============================================================
# 6. Load and evaluate the existing ANN V2 baseline
# ============================================================

if not BASELINE_MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Could not find baseline model at {BASELINE_MODEL_PATH}. "
        "Make sure models/umist_ann_v2.keras exists."
    )

baseline_model = load_model(BASELINE_MODEL_PATH)

baseline_probabilities = baseline_model.predict(
    X_test,
    verbose=0
)
baseline_predictions = np.argmax(baseline_probabilities, axis=1)


def calculate_metrics(y_true, y_pred):
    """Return the requested classification metrics."""
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision (Macro)": precision_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "Recall (Macro)": recall_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "F1 (Macro)": f1_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
    }


baseline_metrics = calculate_metrics(y_test, baseline_predictions)

print("\nANN V2 Baseline Classification Report")
print("=" * 65)
print(
    classification_report(
        y_test,
        baseline_predictions,
        zero_division=0
    )
)


# ============================================================
# 7. Build and train enhanced ANN V2
# ============================================================

enhanced_model = Sequential([
    Input(shape=(X_train_enhanced.shape[1],)),
    Dense(128, activation="relu"),
    Dropout(0.3),
    Dense(64, activation="relu"),
    Dropout(0.2),
    Dense(20, activation="softmax"),
])

enhanced_model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

enhanced_model.summary()

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=15,
    restore_best_weights=True
)

print("\nTraining enhanced ANN V2...")
history = enhanced_model.fit(
    X_train_enhanced,
    y_train,
    validation_data=(X_val_enhanced, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[early_stopping],
    verbose=1
)

enhanced_model.save(ENHANCED_MODEL_PATH)
print(f"\nEnhanced model saved to: {ENHANCED_MODEL_PATH}")


# ============================================================
# 8. Evaluate enhanced ANN V2 on the test set
# ============================================================

enhanced_test_loss, enhanced_test_accuracy = enhanced_model.evaluate(
    X_test_enhanced,
    y_test,
    verbose=0
)

enhanced_probabilities = enhanced_model.predict(
    X_test_enhanced,
    verbose=0
)
enhanced_predictions = np.argmax(enhanced_probabilities, axis=1)

enhanced_metrics = calculate_metrics(y_test, enhanced_predictions)

print("\nEnhanced ANN V2 Classification Report")
print("=" * 65)
print(
    classification_report(
        y_test,
        enhanced_predictions,
        zero_division=0
    )
)

print(f"Enhanced test loss: {enhanced_test_loss:.4f}")
print(f"Enhanced test accuracy: {enhanced_test_accuracy:.4f}")


# ============================================================
# 9. Compare baseline and enhanced ANN V2
# ============================================================

comparison_df = pd.DataFrame(
    [baseline_metrics, enhanced_metrics],
    index=["ANN V2 Baseline", "ANN V2 + K-Means Distances"]
)

comparison_df["Correct Predictions"] = [
    int(np.sum(baseline_predictions == y_test)),
    int(np.sum(enhanced_predictions == y_test))
]

comparison_df["Test Samples"] = len(y_test)

print("\nBaseline vs Enhanced ANN V2")
print("=" * 75)
print(comparison_df.to_string(float_format=lambda value: f"{value:.4f}"))

comparison_path = RESULTS_DIR / "ann_v2_comparison.csv"
comparison_df.to_csv(comparison_path)
print(f"\nComparison saved to: {comparison_path}")

print("\nMetric changes (Enhanced - Baseline)")
for metric in [
    "Accuracy",
    "Precision (Macro)",
    "Recall (Macro)",
    "F1 (Macro)"
]:
    change = enhanced_metrics[metric] - baseline_metrics[metric]
    print(f"{metric}: {change:+.4f} ({change * 100:+.2f} percentage points)")


# ============================================================
# 10. Confusion matrices
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(18, 7))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    baseline_predictions,
    ax=axes[0],
    cmap="Blues",
    colorbar=False
)
axes[0].set_title("ANN V2 Baseline - Confusion Matrix")

ConfusionMatrixDisplay.from_predictions(
    y_test,
    enhanced_predictions,
    ax=axes[1],
    cmap="Greens",
    colorbar=False
)
axes[1].set_title("ANN V2 + K-Means Distances - Confusion Matrix")

plt.tight_layout()

confusion_path = RESULTS_DIR / "baseline_vs_enhanced_confusion_matrices.png"
plt.savefig(confusion_path, dpi=300, bbox_inches="tight")
plt.show()

print(f"Confusion matrices saved to: {confusion_path}")


# ============================================================
# 11. Training curves for the enhanced model
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].plot(history.history["accuracy"], label="Training")
axes[0].plot(history.history["val_accuracy"], label="Validation")
axes[0].set_title("Enhanced ANN V2 - Accuracy")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].legend()

axes[1].plot(history.history["loss"], label="Training")
axes[1].plot(history.history["val_loss"], label="Validation")
axes[1].set_title("Enhanced ANN V2 - Loss")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].legend()

plt.tight_layout()

curves_path = RESULTS_DIR / "enhanced_ann_training_curves.png"
plt.savefig(curves_path, dpi=300, bbox_inches="tight")
plt.show()

print(f"Training curves saved to: {curves_path}")


# ============================================================
# 12. Final summary
# ============================================================

print("\nEXPERIMENT COMPLETED")
print("=" * 65)
print("Baseline ANN V2 accuracy:", f"{baseline_metrics['Accuracy']:.4f}")
print("Enhanced ANN V2 accuracy:", f"{enhanced_metrics['Accuracy']:.4f}")
print("Baseline macro F1:", f"{baseline_metrics['F1 (Macro)']:.4f}")
print("Enhanced macro F1:", f"{enhanced_metrics['F1 (Macro)']:.4f}")
print("Enhanced model:", ENHANCED_MODEL_PATH)
print("Results directory:", RESULTS_DIR)
