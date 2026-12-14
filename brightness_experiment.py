# -*- coding: utf-8 -*-
"""
Created on Sun Dec 10 20:19:07 2026

@author: Abdallah Divker
"""
import numpy as np
import pandas as pd

from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    silhouette_score,
    adjusted_rand_score,
    normalized_mutual_info_score
)
import matplotlib.pyplot as plt
import cv2
import os

data = np.load("data/processed/umist_split.npz")
os.makedirs("results/pca", exist_ok=True)
RESULTS_DIR = "results/pca"

X_train = data["X_train"]
X_val = data["X_val"]
X_test = data["X_test"]

y_train = data["y_train"]
y_val = data["y_val"]
y_test = data["y_test"]

# Original images are flattened 112 x 92 images.
IMAGE_HEIGHT = 112
IMAGE_WIDTH = 92

def standardize_brightness(images):
    processed = []

    for image in images:
        image = image.reshape(IMAGE_HEIGHT, IMAGE_WIDTH).astype(np.float32)

        mean = image.mean()
        std = image.std()

        image = (image - mean) / (std + 1e-8)

        # Scale back to [0, 1]
        image = (image - image.min()) / (image.max() - image.min() + 1e-8)

        processed.append(image.flatten())

    return np.array(processed)


def apply_clahe(images):
    processed = []

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    for image in images:
        image = image.reshape(IMAGE_HEIGHT, IMAGE_WIDTH)

        # Convert [0, 1] pixels to [0, 255]
        image = np.clip(image * 255, 0, 255).astype(np.uint8)

        enhanced = clahe.apply(image)

        # Return to [0, 1]
        enhanced = enhanced.astype(np.float32) / 255.0

        processed.append(enhanced.flatten())

    return np.array(processed)


# Apply transformations independently to each split
X_train_standardized = standardize_brightness(X_train)
X_val_standardized = standardize_brightness(X_val)
X_test_standardized = standardize_brightness(X_test)

X_train_clahe = apply_clahe(X_train)
X_val_clahe = apply_clahe(X_val)
X_test_clahe = apply_clahe(X_test)

print("Original:", X_train.shape)
print("Standardized:", X_train_standardized.shape)
print("CLAHE:", X_train_clahe.shape)


sample_index = 0
original = X_train[sample_index].reshape(112, 92)
standardized = X_train_standardized[sample_index].reshape(112, 92)
clahe = X_train_clahe[sample_index].reshape(112, 92)
fig, axes = plt.subplots(1, 3, figsize=(12, 4))

axes[0].imshow(original, cmap="gray")
axes[0].set_title("Original")

axes[1].imshow(standardized, cmap="gray")
axes[1].set_title("Brightness Standardized")

axes[2].imshow(clahe, cmap="gray")
axes[2].set_title("CLAHE")

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.show()

# ============================================================
# EXPERIMENT CONFIGURATION
# ============================================================

PCA_COMPONENTS = 95

KMEANS_K = 19
DBSCAN_EPS = 9
DBSCAN_MIN_SAMPLES = 3
WARD_CLUSTERS = 37
GMM_COMPONENTS = 25

# Each preprocessing version gets its own PCA model.
preprocessing_versions = {
    "Original": (X_train, X_val, X_test),
    "Brightness Standardized": (
        X_train_standardized,
        X_val_standardized,
        X_test_standardized
    ),
    "CLAHE": (
        X_train_clahe,
        X_val_clahe,
        X_test_clahe
    )
}

all_results = []

# ============================================================
# METRIC CALCULATION
# ============================================================

def calculate_metrics(X, y_true, labels, has_noise=False):

    X = np.asarray(X)
    y_true = np.asarray(y_true)
    labels = np.asarray(labels)

    noise_mask = labels == -1

    if has_noise:
        assigned_mask = ~noise_mask
    else:
        assigned_mask = np.ones(len(labels), dtype=bool)

    assigned_X = X[assigned_mask]
    assigned_labels = labels[assigned_mask]
    assigned_y = y_true[assigned_mask]

    n_clusters = len(np.unique(assigned_labels))
    n_noise = int(noise_mask.sum())
    assigned_samples = int(assigned_mask.sum())

    coverage = assigned_samples / len(labels)

    # Silhouette excludes DBSCAN noise.
    if 1 < n_clusters < assigned_samples:
        silhouette = silhouette_score(
            assigned_X,
            assigned_labels
        )
    else:
        silhouette = np.nan

    # ARI and NMI include all samples, including DBSCAN noise.
    ari = adjusted_rand_score(y_true, labels)
    nmi = normalized_mutual_info_score(y_true, labels)

    # Purity among assigned samples.
    if assigned_samples > 0:
        assigned_table = pd.crosstab(
            assigned_labels,
            assigned_y
        )
        purity_assigned = (
            assigned_table.max(axis=1).sum() / assigned_samples
        )
    else:
        purity_assigned = np.nan

    # Purity with noise treated as an additional cluster.
    full_table = pd.crosstab(labels, y_true)
    purity_all = full_table.max(axis=1).sum() / len(labels)

    return {
        "Clusters": n_clusters,
        "Noise Points": n_noise,
        "Assigned Samples": assigned_samples,
        "Coverage": coverage,
        "Silhouette": silhouette,
        "ARI": ari,
        "NMI": nmi,
        "Purity (Assigned)": purity_assigned,
        "Purity (Including Noise)": purity_all
    }


def save_result(preprocessing, algorithm, split, X, y, labels,
                has_noise=False):

    metrics = calculate_metrics(
        X, y, labels, has_noise
    )

    all_results.append({
        "Preprocessing": preprocessing,
        "Algorithm": algorithm,
        "Split": split,
        **metrics
    })


# ============================================================
# RUN PCA AND CLUSTERING
# ============================================================

for preprocessing_name, datasets in preprocessing_versions.items():

    print("\n" + "=" * 75)
    print(f"PREPROCESSING: {preprocessing_name}")
    print("=" * 75)

    X_train_version, X_val_version, X_test_version = datasets

    # --------------------------------------------------------
    # PCA: Fit on training data only
    # --------------------------------------------------------

    pca = PCA(n_components=PCA_COMPONENTS)

    X_train_pca = pca.fit_transform(X_train_version)
    X_val_pca = pca.transform(X_val_version)
    X_test_pca = pca.transform(X_test_version)

    print("Training PCA:", X_train_pca.shape)
    print("Validation PCA:", X_val_pca.shape)
    print("Testing PCA:", X_test_pca.shape)

    print(
        "Explained variance:",
        round(pca.explained_variance_ratio_.sum(), 4)
    )

    # --------------------------------------------------------
    # K-MEANS
    # --------------------------------------------------------

    kmeans = KMeans(
        n_clusters=KMEANS_K,
        random_state=42,
        n_init=10
    )

    kmeans.fit(X_train_pca)

    kmeans_train = kmeans.labels_
    kmeans_val = kmeans.predict(X_val_pca)
    kmeans_test = kmeans.predict(X_test_pca)

    save_result(
        preprocessing_name, "K-Means", "Train",
        X_train_pca, y_train, kmeans_train
    )

    save_result(
        preprocessing_name, "K-Means", "Validation",
        X_val_pca, y_val, kmeans_val
    )

    save_result(
        preprocessing_name, "K-Means", "Test",
        X_test_pca, y_test, kmeans_test
    )

    # --------------------------------------------------------
    # DBSCAN
    # --------------------------------------------------------

    dbscan = DBSCAN(
        eps=DBSCAN_EPS,
        min_samples=DBSCAN_MIN_SAMPLES
    )

    dbscan_labels = dbscan.fit_predict(X_train_pca)

    save_result(
        preprocessing_name, "DBSCAN", "Train",
        X_train_pca, y_train, dbscan_labels,
        has_noise=True
    )

    # --------------------------------------------------------
    # HIERARCHICAL - WARD
    # --------------------------------------------------------

    ward = AgglomerativeClustering(
        n_clusters=WARD_CLUSTERS,
        linkage="ward"
    )

    ward_labels = ward.fit_predict(X_train_pca)

    save_result(
        preprocessing_name, "Ward", "Train",
        X_train_pca, y_train, ward_labels
    )

    # --------------------------------------------------------
    # GAUSSIAN MIXTURE MODEL
    # --------------------------------------------------------

    gmm = GaussianMixture(
        n_components=GMM_COMPONENTS,
        covariance_type="diag",
        random_state=42
    )

    gmm.fit(X_train_pca)

    gmm_train = gmm.predict(X_train_pca)
    gmm_val = gmm.predict(X_val_pca)
    gmm_test = gmm.predict(X_test_pca)

    save_result(
        preprocessing_name, "GMM", "Train",
        X_train_pca, y_train, gmm_train
    )

    save_result(
        preprocessing_name, "GMM", "Validation",
        X_val_pca, y_val, gmm_val
    )

    save_result(
        preprocessing_name, "GMM", "Test",
        X_test_pca, y_test, gmm_test
    )

    print(f"Completed: {preprocessing_name}")


# ============================================================
# RESULTS TABLE AND CSV EXPORT
# ============================================================

results_df = pd.DataFrame(all_results)

results_df = results_df.round(4)

print("\n" + "=" * 100)
print("BRIGHTNESS PREPROCESSING - CLUSTERING COMPARISON")
print("=" * 100)

print(results_df.to_string(index=False))

output_path = (
    f"{RESULTS_DIR}/brightness_clustering_comparison.csv"
)

results_df.to_csv(output_path, index=False)

print(f"\nSaved results to: {output_path}")



from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    silhouette_score,
    adjusted_rand_score,
    normalized_mutual_info_score
)
import numpy as np
import pandas as pd

# ============================================================
# NORMALIZATION EXPERIMENT
# ============================================================

normalization_methods = {
    "Original": None,
    "MinMax": MinMaxScaler(),
    "StandardScaler": StandardScaler()
}

normalization_results = []

for method_name, scaler in normalization_methods.items():

    print("\n" + "=" * 70)
    print("NORMALIZATION:", method_name)
    print("=" * 70)

    # --------------------------------------------------------
    # NORMALIZE
    # --------------------------------------------------------

    if scaler is None:
        Xtr, Xv, Xte = X_train, X_val, X_test
    else:
        Xtr = scaler.fit_transform(X_train)
        Xv = scaler.transform(X_val)
        Xte = scaler.transform(X_test)

    # --------------------------------------------------------
    # PCA
    # --------------------------------------------------------

    pca = PCA(n_components=95)

    Xtr_pca = pca.fit_transform(Xtr)
    Xv_pca = pca.transform(Xv)
    Xte_pca = pca.transform(Xte)

    print("Train:", Xtr_pca.shape)
    print("Validation:", Xv_pca.shape)
    print("Test:", Xte_pca.shape)
    print("Explained variance:",
          round(pca.explained_variance_ratio_.sum(), 4))

    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

    def evaluate(X, y, labels, has_noise=False):

        noise_mask = labels == -1

        if has_noise:
            mask = ~noise_mask
        else:
            mask = np.ones(len(labels), dtype=bool)

        assigned_labels = labels[mask]
        assigned_y = y[mask]
        assigned_X = X[mask]

        clusters = len(np.unique(assigned_labels))
        assigned = len(assigned_labels)

        silhouette = (
            silhouette_score(assigned_X, assigned_labels)
            if 1 < clusters < assigned else np.nan
        )

        table = pd.crosstab(assigned_labels, assigned_y)
        purity = table.max(axis=1).sum() / assigned if assigned else np.nan

        all_table = pd.crosstab(labels, y)
        purity_all = all_table.max(axis=1).sum() / len(y)

        return {
            "Clusters": clusters,
            "Noise": int(noise_mask.sum()),
            "Coverage": assigned / len(y),
            "Silhouette": silhouette,
            "ARI": adjusted_rand_score(y, labels),
            "NMI": normalized_mutual_info_score(y, labels),
            "Purity": purity,
            "Purity Including Noise": purity_all
        }

    def record(algorithm, split, X, y, labels, has_noise=False):

        metrics = evaluate(X, y, labels, has_noise)

        normalization_results.append({
            "Normalization": method_name,
            "Algorithm": algorithm,
            "Split": split,
            **metrics
        })

    # --------------------------------------------------------
    # K-MEANS
    # --------------------------------------------------------

    kmeans = KMeans(
        n_clusters=19,
        random_state=42,
        n_init=10
    )

    kmeans.fit(Xtr_pca)

    record("K-Means", "Train", Xtr_pca, y_train, kmeans.labels_)
    record("K-Means", "Validation", Xv_pca, y_val,
           kmeans.predict(Xv_pca))
    record("K-Means", "Test", Xte_pca, y_test,
           kmeans.predict(Xte_pca))

    # --------------------------------------------------------
    # DBSCAN
    # --------------------------------------------------------

    dbscan = DBSCAN(eps=9, min_samples=3)
    dbscan_labels = dbscan.fit_predict(Xtr_pca)

    record("DBSCAN", "Train", Xtr_pca, y_train,
           dbscan_labels, has_noise=True)

    # --------------------------------------------------------
    # WARD
    # --------------------------------------------------------

    ward = AgglomerativeClustering(
        n_clusters=37,
        linkage="ward"
    )

    ward_labels = ward.fit_predict(Xtr_pca)

    record("Ward", "Train", Xtr_pca, y_train, ward_labels)

    # --------------------------------------------------------
    # GMM
    # --------------------------------------------------------

    gmm = GaussianMixture(
        n_components=25,
        covariance_type="diag",
        random_state=42
    )

    gmm.fit(Xtr_pca)

    record("GMM", "Train", Xtr_pca, y_train,
           gmm.predict(Xtr_pca))
    record("GMM", "Validation", Xv_pca, y_val,
           gmm.predict(Xv_pca))
    record("GMM", "Test", Xte_pca, y_test,
           gmm.predict(Xte_pca))

    print("Completed:", method_name)


# ============================================================
# EXPORT RESULTS
# ============================================================

normalization_df = pd.DataFrame(normalization_results)

print("\nNORMALIZATION COMPARISON")
print(normalization_df.round(4).to_string(index=False))

output_path = (
    f"{RESULTS_DIR}/normalization_clustering_comparison.csv"
)

normalization_df.to_csv(output_path, index=False)

print("\nSaved to:", output_path)

