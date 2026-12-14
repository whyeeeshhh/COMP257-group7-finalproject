# -*- coding: utf-8 -*-
"""
Created on Sun Nov 28 15:27:31 2026

@author: Abdallah Divker
"""
import os
os.environ["OMP_NUM_THREADS"] = "2"

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import math

from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    silhouette_score,
    adjusted_rand_score,
    normalized_mutual_info_score
)
from scipy.cluster.hierarchy import linkage, dendrogram

data = np.load("data/processed/umist_split.npz")
os.makedirs("results/pca", exist_ok=True)
RESULTS_DIR = "results/pca"

X_train = data["X_train"]
X_val = data["X_val"]
X_test = data["X_test"]

y_train = data["y_train"]
y_val = data["y_val"]
y_test = data["y_test"]

## PCA Dimensionality Reduction for clustering algorithms
pca = PCA(n_components=0.95)
X_train_pca = pca.fit_transform(X_train)
X_val_pca = pca.transform(X_val)
X_test_pca = pca.transform(X_test)

print(f"Training: {X_train_pca.shape}")
print(f"Validation: {X_val_pca.shape}")
print(f"Testing: {X_test_pca.shape}")

## K-Means clustering

# K-MEANS - FIND OPTIMAL K
silhouette_scores = []
kmeans_val_scores = []
k_values = range(2, 21)

for k in k_values:

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    # Fit using training data
    model.fit(X_train_pca)

    # Training silhouette
    train_clusters = model.predict(X_train_pca)
    train_score = silhouette_score(X_train_pca, train_clusters)
    silhouette_scores.append(train_score)

    # Validation silhouette
    val_clusters = model.predict(X_val_pca)
    val_score = silhouette_score(X_val_pca, val_clusters)
    kmeans_val_scores.append(val_score)

    print(
        f"K = {k}, "
        f"Training Silhouette = {train_score:.4f}, "
        f"Validation Silhouette = {val_score:.4f}"
    )

# Visualize results
plt.figure(figsize=(9, 5))

plt.plot(k_values, silhouette_scores, marker='o', label='Training')
plt.plot(k_values, kmeans_val_scores, marker='s', label='Validation')

plt.xlabel("Number of Clusters (K)")
plt.ylabel("Silhouette Score")
plt.title("K-Means - Optimal Number of Clusters")
plt.xticks(list(k_values))
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()

# Select the best K using validation silhouette
best_k = list(k_values)[np.argmax(kmeans_val_scores)]
print(f"\nSelected K: {best_k}")

# Fit final K-Means model
kmeans = KMeans(
    n_clusters=best_k,
    random_state=42,
    n_init=10
)
kmeans.fit(X_train_pca)

# Generate final cluster labels
kmeans_train_clusters = kmeans.predict(X_train_pca)
kmeans_val_clusters = kmeans.predict(X_val_pca)
kmeans_test_clusters = kmeans.predict(X_test_pca)

# Evaluate clustering
print("\nK-Means Results")
print("Number of clusters:", kmeans.n_clusters)
print("Training Silhouette Score:", silhouette_score(X_train_pca, kmeans_train_clusters))
print("Validation Silhouette Score:", silhouette_score(X_val_pca, kmeans_val_clusters))
print("Testing Silhouette Score:", silhouette_score(X_test_pca, kmeans_test_clusters))
print("Testing Adjusted Rand Index:", adjusted_rand_score(y_test, kmeans_test_clusters))
print("Testing Normalized Mutual Information:", normalized_mutual_info_score(y_test, kmeans_test_clusters))

# K-MEANS CLUSTER VISUALIZATION
plt.figure(figsize=(8, 6))
scatter = plt.scatter(
    X_test_pca[:, 0],
    X_test_pca[:, 1],
    c=kmeans_test_clusters,
    cmap='tab20',
    s=45,
    alpha=0.8
)

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title(f"UMIST Dataset - K-Means ({best_k} Clusters)")
plt.colorbar(scatter, label="Cluster")
plt.grid()
plt.tight_layout()
plt.show()

## Cluster vs actual identity
# Compare K-Means clusters with actual test identities
cluster_comparison = pd.crosstab(
    pd.Series(y_test, name="Actual Identity"),
    pd.Series(kmeans_test_clusters, name="K-Means Cluster")
)

print("\nK-Means: Cluster vs Actual Identity")
print(cluster_comparison.to_string())

plt.figure(figsize=(13, 8))
sns.heatmap(
    cluster_comparison,
    annot=True,
    fmt="d",
    cmap="Blues",
    linewidths=0.5
)

plt.title("K-Means Clusters vs Actual Face Identities")
plt.xlabel("Predicted K-Means Cluster")
plt.ylabel("Actual Identity")
plt.tight_layout()
plt.show()

## DBSCAN CLUSTERING

# Initialize DBSCAN
dbscan = DBSCAN(eps=5, min_samples=5)

# Fit DBSCAN on training data
dbscan_train_clusters = dbscan.fit_predict(X_train_pca)

# Evaluate training clusters
print("\nDBSCAN Results")
n_clusters = len(set(dbscan_train_clusters) - {-1})
n_noise = list(dbscan_train_clusters).count(-1)
non_noise = dbscan_train_clusters != -1
coverage = np.sum(non_noise) / len(dbscan_train_clusters)

print("Number of clusters:", n_clusters)
print("Number of noise points:", n_noise)
print(f"Coverage: {coverage:.2%}")


n_assigned = np.sum(non_noise)
n_valid_clusters = len(set(dbscan_train_clusters[non_noise]))

if 2 <= n_valid_clusters < n_assigned:
    print(
        "Training Silhouette Score (excluding noise):",
        silhouette_score(
            X_train_pca[non_noise],
            dbscan_train_clusters[non_noise]
        )
    )
else:
    print("Silhouette Score: Cannot be calculated")
    
print("Training Adjusted Rand Index:", adjusted_rand_score(y_train, dbscan_train_clusters))
print("Training Normalized Mutual Information:", normalized_mutual_info_score(y_train, dbscan_train_clusters))

## DBSCAN - refined parameter comparison
eps_values = [7, 8, 9, 10, 11, 12, 13, 14, 15]
min_samples_values = [3, 5, 8, 10]
dbscan_results = []

for min_samples in min_samples_values:
    for eps in eps_values:
        model = DBSCAN(
            eps=eps,
            min_samples=min_samples
        )

        clusters = model.fit_predict(X_train_pca)
        n_clusters = len(set(clusters) - {-1})
        n_noise = np.sum(clusters == -1)

        # Exclude noise when calculating silhouette
        non_noise = clusters != -1
        valid_clusters = clusters[non_noise]
        valid_data = X_train_pca[non_noise]

        if 2 <= len(set(valid_clusters)) < len(valid_clusters):
            silhouette = silhouette_score(
                valid_data,
                valid_clusters
            )
        else:
            silhouette = np.nan

        ari = adjusted_rand_score(y_train, clusters)
        nmi = normalized_mutual_info_score(y_train, clusters)
        dbscan_results.append({
            "Epsilon": eps,
            "Min Samples": min_samples,
            "Clusters": n_clusters,
            "Noise": n_noise,
            "Silhouette": silhouette,
            "ARI": ari,
            "NMI": nmi
        })

dbscan_results_df = pd.DataFrame(dbscan_results)
print("DBSCAN Refined Parameter Comparison")
print(dbscan_results_df.round(4).to_string(index=False))

## DBSCAN - Selected Model
dbscan = DBSCAN(eps=9, min_samples=3)
dbscan_train_clusters = dbscan.fit_predict(X_train_pca)

n_clusters = len(set(dbscan_train_clusters) - {-1})
n_noise = np.sum(dbscan_train_clusters == -1)
non_noise = dbscan_train_clusters != -1

if len(set(dbscan_train_clusters[non_noise])) >= 2:
    silhouette = silhouette_score(
        X_train_pca[non_noise],
        dbscan_train_clusters[non_noise]
    )
else:
    silhouette = np.nan

ari = adjusted_rand_score(y_train, dbscan_train_clusters)
nmi = normalized_mutual_info_score(y_train, dbscan_train_clusters)
print("Selected DBSCAN Results")
print("Number of clusters:", n_clusters)
print("Number of noise points:", n_noise)
print("Training Silhouette Score:", silhouette)
print("Training Adjusted Rand Index:", ari)
print("Training Normalized Mutual Information:", nmi)

# Visualize DBSCAN clusters using the first two principal components
plt.figure(figsize=(10, 7))
unique_clusters = np.unique(dbscan_train_clusters)
for cluster in unique_clusters:
    mask = dbscan_train_clusters == cluster
    if cluster == -1:
        plt.scatter(
            X_train_pca[mask, 0],
            X_train_pca[mask, 1],
            color="black",
            marker="x",
            label="Noise",
            alpha=0.7
        )
    else:
        plt.scatter(
            X_train_pca[mask, 0],
            X_train_pca[mask, 1],
            label=f"Cluster {cluster}",
            alpha=0.7
        )
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("DBSCAN Clustering - PCA Visualization")
plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
plt.tight_layout()
plt.show()

# Compare DBSCAN clusters with actual identity labels
dbscan_heatmap = pd.crosstab(
    y_train,
    dbscan_train_clusters,
    rownames=["Actual Identity"],
    colnames=["DBSCAN Cluster"]
)
plt.figure(figsize=(16, 9))

sns.heatmap(
    dbscan_heatmap,
    cmap="viridis",
    annot=False
)
plt.title("DBSCAN Clusters vs. Actual Face Identities")
plt.xlabel("DBSCAN Cluster")
plt.ylabel("Actual Identity")
plt.tight_layout()
plt.show()

## HIERARCHIAL CLUSTERING

# experimenting with multiple linkages to find the optimal clusters
linkage_methods = ["ward", "complete", "average", "single"]
hierarchical_results = []

for linkage_method in linkage_methods:
    model = AgglomerativeClustering(
        n_clusters=20,
        linkage=linkage_method
    )
    labels = model.fit_predict(X_train_pca)
    silhouette = silhouette_score(X_train_pca, labels)
    ari = adjusted_rand_score(y_train, labels)
    nmi = normalized_mutual_info_score(y_train, labels)

    hierarchical_results.append({
        "Linkage": linkage_method,
        "Clusters": len(set(labels)),
        "Silhouette": silhouette,
        "ARI": ari,
        "NMI": nmi
    })

    print(f"\nLinkage: {linkage_method}")
    print(f"Silhouette Score: {silhouette:.4f}")
    print(f"ARI: {ari:.4f}")
    print(f"NMI: {nmi:.4f}")

hierarchical_df = pd.DataFrame(hierarchical_results)
print(
    hierarchical_df.sort_values(
        by="ARI",
        ascending=False
    ).to_string(index=False)
)

# Test different numbers of clusters using Ward linkage
cluster_values = [10, 15, 20, 25, 30, 35, 40]
ward_cluster_results = []

for n_clusters in cluster_values:
    model = AgglomerativeClustering(
        n_clusters=n_clusters,
        linkage="ward"
    )
    labels = model.fit_predict(X_train_pca)
    silhouette = silhouette_score(X_train_pca, labels)
    ari = adjusted_rand_score(y_train, labels)
    nmi = normalized_mutual_info_score(y_train, labels)

    ward_cluster_results.append({
        "Clusters": n_clusters,
        "Silhouette": silhouette,
        "ARI": ari,
        "NMI": nmi
    })

    print(f"\nNumber of clusters: {n_clusters}")
    print(f"Silhouette Score: {silhouette:.4f}")
    print(f"ARI: {ari:.4f}")
    print(f"NMI: {nmi:.4f}")

# Create results table
ward_cluster_df = pd.DataFrame(ward_cluster_results)

print("\nWard Linkage - Cluster Count Comparison")
print(ward_cluster_df.to_string(index=False))

#Visualization
metrics = ["Silhouette", "ARI", "NMI"]
for metric in metrics:
    plt.figure(figsize=(8, 5))
    plt.plot(
        ward_cluster_df["Clusters"],
        ward_cluster_df[metric],
        marker="o"
    )
    plt.title(f"Ward Linkage - {metric} vs Number of Clusters")
    plt.xlabel("Number of Clusters")
    plt.ylabel(metric)
    plt.xticks(cluster_values)
    plt.grid(True, alpha=0.3)
    plt.show()

# Test different numbers of clusters using Ward linkage
cluster_values = [32, 33, 34, 35, 36, 37, 38]
ward_cluster_results = []

for n_clusters in cluster_values:
    model = AgglomerativeClustering(
        n_clusters=n_clusters,
        linkage="ward"
    )
    labels = model.fit_predict(X_train_pca)
    silhouette = silhouette_score(X_train_pca, labels)
    ari = adjusted_rand_score(y_train, labels)
    nmi = normalized_mutual_info_score(y_train, labels)

    ward_cluster_results.append({
        "Clusters": n_clusters,
        "Silhouette": silhouette,
        "ARI": ari,
        "NMI": nmi
    })

    print(f"\nNumber of clusters: {n_clusters}")
    print(f"Silhouette Score: {silhouette:.4f}")
    print(f"ARI: {ari:.4f}")
    print(f"NMI: {nmi:.4f}")

# Create results table
ward_cluster_df = pd.DataFrame(ward_cluster_results)
print("\nWard Linkage - Cluster Count Comparison")
print(ward_cluster_df.to_string(index=False))

# Generate the Ward linkage matrix using training data
Z_ward = linkage(
    X_train_pca,
    method="ward",
    metric="euclidean"
)

# Calculate the cut height for 37 clusters
n_samples = len(X_train_pca)
n_clusters = 37
lower_height = Z_ward[n_samples - n_clusters - 1, 2]
upper_height = Z_ward[n_samples - n_clusters, 2]
cut_height = (lower_height + upper_height) / 2

print(f"Number of training samples: {n_samples}")
print(f"Target number of clusters: {n_clusters}")
print(f"Cut height: {cut_height:.4f}")

plt.figure(figsize=(18, 8))

dendrogram(
    Z_ward,
    color_threshold=cut_height,
    above_threshold_color="grey",
    no_labels=True
)

plt.axhline(
    y=cut_height,
    color="red",
    linestyle="--",
    linewidth=2,
    label=f"Cut for {n_clusters} clusters"
)

plt.title("Ward Hierarchical Clustering Dendrogram (37 Clusters)")
plt.xlabel("Training Samples")
plt.ylabel("Ward Linkage Distance")
plt.legend()
plt.tight_layout()
plt.show()

ward_37 = AgglomerativeClustering(
    n_clusters=37,
    linkage="ward"
)

ward_37_labels = ward_37.fit_predict(X_train_pca)

print("Number of clusters:", len(np.unique(ward_37_labels)))
print("Silhouette Score:", silhouette_score(X_train_pca, ward_37_labels))
print("ARI:", adjusted_rand_score(y_train, ward_37_labels))
print("NMI:", normalized_mutual_info_score(y_train, ward_37_labels))

#recreate cluster labels
kmeans_labels = kmeans_train_clusters
dbscan_labels = dbscan_train_clusters
ward_labels = ward_37_labels

print("K-Means clusters:", len(set(kmeans_labels)))
print("DBSCAN clusters:", len(set(dbscan_labels)) - (1 if -1 in dbscan_labels else 0))
print("DBSCAN noise points:", np.sum(dbscan_labels == -1))
print("Ward clusters:", len(set(ward_labels)))

# First two PCA components, for visualization only
X_train_2d = X_train_pca[:, :2]

# Store clustering results
clustering_results = {
    f"K-Means ({best_k} Clusters)": kmeans_labels,
    "DBSCAN (eps=9, min_samples=3)": dbscan_labels,
    "Ward Hierarchical (37 Clusters)": ward_labels
}

fig, axes = plt.subplots(1, 3, figsize=(21, 6))

for ax, (method, labels) in zip(axes, clustering_results.items()):

    unique_labels = np.unique(labels)
    non_noise = unique_labels[unique_labels != -1]

    # Plot DBSCAN noise separately
    if -1 in unique_labels:
        noise_mask = labels == -1

        ax.scatter(
            X_train_2d[noise_mask, 0],
            X_train_2d[noise_mask, 1],
            c="lightgrey",
            marker="x",
            s=35,
            label="Noise",
            alpha=0.8
        )

    # Plot individual clusters
    for i, cluster in enumerate(non_noise):
        mask = labels == cluster

        ax.scatter(
            X_train_2d[mask, 0],
            X_train_2d[mask, 1],
            color=plt.cm.turbo(
                i / max(len(non_noise) - 1, 1)
            ),
            s=25,
            alpha=0.75,
            label=f"Cluster {cluster}"
        )

    ax.set_title(method)
    ax.set_xlabel("Principal Component 1")
    ax.set_ylabel("Principal Component 2")
    ax.grid(alpha=0.2)

    # Show legend only for K-Means
    if "K-Means" in method:
        ax.legend(fontsize=7, loc="best")

plt.suptitle(
    "Comparison of Clustering Results in 2D PCA Space",
    fontsize=15
)

plt.tight_layout()

plt.savefig(
    f"{RESULTS_DIR}/pca_clustering_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# Reshape normalized training images back to 112 x 92
X_train_images = X_train.reshape(-1, 112, 92)

def display_cluster_faces(X_images, true_labels, cluster_labels, method_name, max_faces=12):
    rng = np.random.default_rng(42)
    for cluster in np.unique(cluster_labels):
        indices = np.where(cluster_labels == cluster)[0]

        # Randomly sample faces if a cluster is large
        if max_faces is not None and len(indices) > max_faces:
            indices = np.sort(
                rng.choice(indices, size=max_faces, replace=False)
            )

        n_faces = len(indices)
        cols = min(6, n_faces)
        rows = math.ceil(n_faces / cols)
        fig, axes = plt.subplots(
            rows,
            cols,
            figsize=(cols * 2, rows * 2.5),
            squeeze=False
        )

        for ax, idx in zip(axes.flat, indices):
            ax.imshow(X_images[idx], cmap="gray")
            ax.set_title(
                f"Person: {true_labels[idx]}",
                fontsize=9
            )
            ax.axis("off")

        for ax in axes.flat[n_faces:]:
            ax.axis("off")

        cluster_name = (
            "Noise" if cluster == -1
            else f"Cluster {cluster}"
        )

        fig.suptitle(
            f"{method_name} - {cluster_name} "
            f"({np.sum(cluster_labels == cluster)} total faces)",
            fontsize=13
        )

        plt.tight_layout()
        plt.show()

X_train_images = X_train.reshape(-1, 112, 92)

def evaluate_clustering(X, true_labels, predicted_labels):
    X = np.asarray(X)
    true_labels = np.asarray(true_labels)
    predicted_labels = np.asarray(predicted_labels)

    if len(X) != len(true_labels) or len(X) != len(predicted_labels):
        raise ValueError("X, true_labels, and predicted_labels must have equal lengths.")
    if len(X) == 0:
        raise ValueError("Cannot evaluate clustering on an empty dataset.")
    n_clusters = len(np.unique(predicted_labels))

    if 1 < n_clusters < len(predicted_labels):
        silhouette = silhouette_score(X, predicted_labels)
    else:
        silhouette = np.nan

    ari = adjusted_rand_score(true_labels, predicted_labels)
    nmi = normalized_mutual_info_score(true_labels, predicted_labels)
    return {
        "Clusters": n_clusters,
        "Silhouette": silhouette,
        "ARI": ari,
        "NMI": nmi
    }

## Gaussian Mixture Models
gmm_components = [10, 15, 20, 25, 30, 35, 37, 40]
gmm_results = []
gmm_models = {}

for n in gmm_components:
    gmm = GaussianMixture(
        n_components=n,
        covariance_type="diag",
        n_init=3,
        max_iter=500,
        reg_covar=1e-5,
        random_state=42
    )

    gmm.fit(X_train_pca)
    train_labels = gmm.predict(X_train_pca)
    val_labels = gmm.predict(X_val_pca)

    train_metrics = evaluate_clustering(
        X_train_pca,
        y_train,
        train_labels
    )
    val_metrics = evaluate_clustering(
        X_val_pca,
        y_val,
        val_labels
    )

    gmm_results.append({
        "Requested Components": n,
        "Clusters": train_metrics["Clusters"],
        "Train Silhouette": train_metrics["Silhouette"],
        "Validation Silhouette": val_metrics["Silhouette"],
        "ARI": train_metrics["ARI"],
        "NMI": train_metrics["NMI"]
    })

    gmm_models[n] = (gmm, train_labels)

gmm_results_df = pd.DataFrame(gmm_results)

print("GMM Results:")
print(gmm_results_df.round(4).to_string(index=False))

gmm_results_df.to_csv(
    f"{RESULTS_DIR}/gmm_comparison.csv",
    index=False
)

gmm_comparison = gmm_results_df.copy()
gmm_comparison["Algorithm"] = "GMM"
gmm_comparison["Configuration"] = (
    gmm_comparison["Requested Components"]
)

valid_gmm_results = gmm_results_df.dropna(
    subset=["Validation Silhouette"]
)

if valid_gmm_results.empty:
    raise ValueError(
        "No GMM configuration produced a valid validation silhouette."
    )

best_gmm_row = valid_gmm_results.loc[
    valid_gmm_results["Validation Silhouette"].idxmax()
]

best_gmm_n = int(best_gmm_row["Requested Components"])
best_gmm, gmm_labels = gmm_models[best_gmm_n]

print("Best GMM configuration:", best_gmm_n)
print("GMM training metrics:")
print(evaluate_clustering(X_train_pca, y_train, gmm_labels))

clustering_results = {
    "K-Means": kmeans_labels,
    "DBSCAN": dbscan_labels,
    "Ward": ward_labels,
    "GMM": gmm_labels
}

# Verify that every algorithm uses the same training samples
for method, labels in clustering_results.items():
    assert len(labels) == len(X_train_pca), (
        f"{method}: label count does not match training data"
    )

print("Training samples:", len(X_train_pca))
print("PCA features:", X_train_pca.shape[1])

for method, labels in clustering_results.items():
    print(
        f"{method}: {len(np.unique(labels))} assigned labels"
    )
    
# Reconstruct normalized training images
X_train_images = X_train.reshape(-1, 112, 92)

# Display training faces grouped by cluster
for method, labels in clustering_results.items():
    display_cluster_faces(
        X_train_images,
        y_train,
        labels,
        method,
        max_faces=12
    )

def calculate_cluster_purity(true_labels, predicted_labels):
    true_labels = np.asarray(true_labels)
    predicted_labels = np.asarray(predicted_labels)

    assigned_mask = predicted_labels != -1

    assigned_true = true_labels[assigned_mask]
    assigned_pred = predicted_labels[assigned_mask]

    if len(assigned_pred) == 0:
        return np.nan, 0, 0, 0, np.nan

    composition = pd.crosstab(
        assigned_pred,
        assigned_true
    )

    dominant_counts = composition.max(axis=1)
    correct_assignments = dominant_counts.sum()

    assigned_count = len(assigned_pred)
    purity = correct_assignments / assigned_count
    coverage = assigned_count / len(true_labels)

    if np.any(~assigned_mask):
        noise_true = true_labels[~assigned_mask]

        noise_purity_contribution = (
            pd.Series(noise_true).value_counts().max()
        )

        all_sample_purity = (
            correct_assignments + noise_purity_contribution
        ) / len(true_labels)
    else:
        all_sample_purity = purity

    return (
        purity,
        assigned_count,
        len(composition),
        coverage,
        all_sample_purity
    )

comparison_results = []
for method, labels in clustering_results.items():

    metrics = evaluate_clustering(
        X_train_pca,
        y_train,
        labels
    )

    purity, assigned_count, cluster_count, coverage, all_purity = (
        calculate_cluster_purity(y_train, labels)
    )

    comparison_results.append({
        "Algorithm": method,
        "Clusters": cluster_count,
        "Assigned Samples": assigned_count,
        "Coverage": coverage,
        "Silhouette": metrics["Silhouette"],
        "ARI": metrics["ARI"],
        "NMI": metrics["NMI"],
        "Purity (Assigned)": purity,
        "Purity (Including Noise)": all_purity
    })

final_comparison_df = pd.DataFrame(comparison_results)
print(final_comparison_df.round(4).to_string(index=False))

cluster_composition_tables = {}

for method, labels in clustering_results.items():

    composition = pd.crosstab(
        pd.Series(labels, name="Cluster"),
        pd.Series(y_train, name="Actual Person")
    )

    cluster_composition_tables[method] = composition

    print(f"\n{'=' * 70}")
    print(f"{method} - Cluster Composition")
    print(f"{'=' * 70}")

    print(composition.to_string())

cluster_purity_tables = {}

for method, labels in clustering_results.items():
    rows = []

    for cluster in np.unique(labels):

        mask = labels == cluster

        # Identify the dominant actual person in this cluster
        person_counts = pd.Series(y_train[mask]).value_counts()

        dominant_person = person_counts.index[0]
        dominant_count = person_counts.iloc[0]
        cluster_size = mask.sum()

        rows.append({
            "Cluster": cluster,
            "Dominant Person": dominant_person,
            "Cluster Size": cluster_size,
            "Dominant Count": dominant_count,
            "Purity": dominant_count / cluster_size
        })

    purity_table = pd.DataFrame(rows)

    cluster_purity_tables[method] = purity_table

    print(f"\n{method} - Cluster Purity")
    print(purity_table.round(4).to_string(index=False))


fig, axes = plt.subplots(1, 3, figsize=(17, 5))
metrics = [
    ("ARI", "Adjusted Rand Index"),
    ("NMI", "Normalized Mutual Information"),
    ("Purity (Assigned)", "Cluster Purity")
]

for ax, (column, title) in zip(axes, metrics):

    ax.bar(
        final_comparison_df["Algorithm"],
        final_comparison_df[column]
    )

    ax.set_title(title)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.tick_params(axis="x", rotation=30)
    ax.grid(axis="y", alpha=0.3)

plt.suptitle("Training Clustering Algorithm Performance Comparison")
plt.tight_layout()
plt.show()

final_comparison_df.to_csv(
    f"{RESULTS_DIR}/clustering_algorithm_comparison.csv",
    index=False
)

for method, table in cluster_composition_tables.items():
    filename = (
        f"{RESULTS_DIR}/composition_"
        + method.lower().replace(" ", "_")
        + ".csv"
    )
    table.to_csv(filename)

for method, table in cluster_purity_tables.items():
    filename = (
        f"{RESULTS_DIR}/purity_"
        + method.lower().replace(" ", "_")
        + ".csv"
    )
    table.to_csv(filename)

print("All clustering comparison tables exported successfully.")

"""## Cluster Evaluations"""

# Predict test cluster assignments using the fitted model
kmeans_test_labels = kmeans.predict(X_test_pca)

kmeans_test_metrics = evaluate_clustering(
    X_test_pca,
    y_test,
    kmeans_test_labels
)

print("K-Means Test Results:")
print(kmeans_test_metrics)

# Predict test cluster assignments using the fitted GMM
gmm_test_labels = best_gmm.predict(X_test_pca)

gmm_test_metrics = evaluate_clustering(
    X_test_pca,
    y_test,
    gmm_test_labels
)

print("GMM Test Results:")
print(gmm_test_metrics)

# Map encoded identity labels (0-19) to UMIST person IDs (1a-1t)
identity_names = {
    i: f"1{chr(97 + i)}"
    for i in range(20)
}

def generate_test_cluster_tables(true_labels, predicted_labels, method_name):

    # Convert encoded ground-truth labels to person IDs
    actual_people = pd.Series(true_labels).map(identity_names)

    # Build cluster composition table
    composition = pd.crosstab(
        pd.Series(predicted_labels, name="Predicted Cluster"),
        pd.Series(actual_people, name="Actual Person")
    )

    # Ensure all identities represented in the test set appear as columns
    expected_people = [
        identity_names[i]
        for i in sorted(np.unique(true_labels))
    ]

    composition = composition.reindex(
        columns=expected_people,
        fill_value=0
    )

    # Calculate cluster-level purity
    cluster_sizes = composition.sum(axis=1)
    dominant_counts = composition.max(axis=1)
    dominant_people = composition.idxmax(axis=1)

    purity_table = pd.DataFrame({
        "Dominant Person": dominant_people,
        "Dominant Count": dominant_counts,
        "Cluster Size": cluster_sizes,
        "Purity (%)": (
            dominant_counts / cluster_sizes * 100
        ).round(2)
    })

    # Calculate weighted overall purity
    overall_purity = (
        dominant_counts.sum() / cluster_sizes.sum()
    )

    # Calculate composition percentages within each cluster
    composition_percentages = (
        composition.div(cluster_sizes, axis=0) * 100
    ).round(2)

    print("=" * 70)
    print(f"{method_name} - TEST SET CLUSTER COMPOSITION")
    print("=" * 70)

    print("\nCluster Composition (Image Counts):")
    print(composition.to_string())

    print("\nCluster Composition (Percentages):")
    print(composition_percentages.to_string())


    print("\nCluster-Level Purity:")
    print(purity_table.to_string())

    print(f"\nNumber of test clusters: {len(composition)}")
    print(f"Total test images: {cluster_sizes.sum()}")
    print(f"Overall weighted purity: {overall_purity:.4f}")
    print(f"Overall weighted purity: {overall_purity * 100:.2f}%")

    return composition, composition_percentages, purity_table, overall_purity


# K-Means test evaluation
(
    kmeans_test_composition,
    kmeans_test_composition_pct,
    kmeans_test_purity,
    kmeans_test_overall_purity
) = generate_test_cluster_tables(
    y_test,
    kmeans_test_labels,
    "K-Means"
)


# GMM test evaluation
(
    gmm_test_composition,
    gmm_test_composition_pct,
    gmm_test_purity,
    gmm_test_overall_purity
) = generate_test_cluster_tables(
    y_test,
    gmm_test_labels,
    "GMM"
)

test_purity_comparison = pd.DataFrame({
    "Algorithm": ["K-Means", "GMM"],
    "Test Clusters": [
        len(kmeans_test_composition),
        len(gmm_test_composition)
    ],
    "Test Samples": [
        len(y_test),
        len(y_test)
    ],
    "Overall Purity": [
        kmeans_test_overall_purity,
        gmm_test_overall_purity
    ]
})

test_purity_comparison["Overall Purity (%)"] = (
    test_purity_comparison["Overall Purity"] * 100
).round(2)

print(test_purity_comparison.round(4).to_string(index=False))
test_purity_comparison.to_csv(
    f"{RESULTS_DIR}/test_purity_comparison.csv",
    index=False
)

kmeans_test_composition.to_csv(
    f"{RESULTS_DIR}/kmeans_test_composition.csv"
)

kmeans_test_composition_pct.to_csv(
    f"{RESULTS_DIR}/kmeans_test_composition_percentages.csv"
)

kmeans_test_purity.to_csv(
    f"{RESULTS_DIR}/kmeans_test_cluster_purity.csv"
)

gmm_test_composition.to_csv(
    f"{RESULTS_DIR}/gmm_test_composition.csv"
)

gmm_test_composition_pct.to_csv(
    f"{RESULTS_DIR}/gmm_test_composition_percentages.csv"
)

gmm_test_purity.to_csv(
    f"{RESULTS_DIR}/gmm_test_cluster_purity.csv"
)

# Reconstruct original test images
X_test_images = X_test.reshape(-1, 112, 92)

# Display K-Means test clusters
display_cluster_faces(
    X_test_images,
    y_test,
    kmeans_test_labels,
    "K-Means Test",
    max_faces=12
)

# Display GMM test clusters
display_cluster_faces(
    X_test_images,
    y_test,
    gmm_test_labels,
    "GMM Test",
    max_faces=12
)


# ============================================================
# CONSOLIDATED CLUSTERING RESULTS
# ============================================================

def get_clustering_metrics(X, y_true, labels, exclude_noise=False):
    """
    Calculate consistent clustering metrics.
    For DBSCAN, silhouette and purity are calculated on
    assigned samples, while ARI and NMI include noise.
    """

    X = np.asarray(X)
    y_true = np.asarray(y_true)
    labels = np.asarray(labels)

    noise_mask = labels == -1
    assigned_mask = ~noise_mask if exclude_noise else np.ones(len(labels), dtype=bool)

    assigned_labels = labels[assigned_mask]
    assigned_X = X[assigned_mask]
    assigned_y = y_true[assigned_mask]

    n_clusters = len(np.unique(assigned_labels))
    n_noise = int(np.sum(noise_mask))
    coverage = float(np.mean(~noise_mask))

    if 1 < n_clusters < len(assigned_labels):
        silhouette = silhouette_score(assigned_X, assigned_labels)
    else:
        silhouette = np.nan

    ari = adjusted_rand_score(y_true, labels)
    nmi = normalized_mutual_info_score(y_true, labels)

    if len(assigned_labels) > 0:
        composition = pd.crosstab(
            assigned_labels,
            assigned_y
        )
        purity = composition.max(axis=1).sum() / len(assigned_labels)
    else:
        purity = np.nan

    return {
        "Clusters": n_clusters,
        "Noise Points": n_noise,
        "Assigned Samples": int(np.sum(assigned_mask)),
        "Coverage": coverage,
        "Silhouette": silhouette,
        "ARI": ari,
        "NMI": nmi,
        "Purity": purity
    }


consolidated_results = []


def add_result(algorithm, configuration, split, X, y, labels,
               exclude_noise=False):

    metrics = get_clustering_metrics(
        X,
        y,
        labels,
        exclude_noise=exclude_noise
    )

    consolidated_results.append({
        "Algorithm": algorithm,
        "Configuration": configuration,
        "Split": split,
        "Samples": len(labels),
        **metrics
    })


# ------------------------------------------------------------
# K-MEANS
# ------------------------------------------------------------

add_result(
    "K-Means",
    f"k={best_k}, random_state=42, n_init=10",
    "Train",
    X_train_pca, y_train, kmeans_train_clusters
)

add_result(
    "K-Means",
    f"k={best_k}, random_state=42, n_init=10",
    "Validation",
    X_val_pca, y_val, kmeans_val_clusters
)

add_result(
    "K-Means",
    f"k={best_k}, random_state=42, n_init=10",
    "Test",
    X_test_pca, y_test, kmeans_test_labels
)


# ------------------------------------------------------------
# DBSCAN
# ------------------------------------------------------------

add_result(
    "DBSCAN",
    "eps=9, min_samples=3",
    "Train",
    X_train_pca, y_train, dbscan_train_clusters,
    exclude_noise=True
)

# DBSCAN has no native predict() method.
# Validation and test results are intentionally not generated.


# ------------------------------------------------------------
# HIERARCHICAL - WARD
# ------------------------------------------------------------

add_result(
    "Hierarchical (Ward)",
    "linkage=ward, n_clusters=37",
    "Train",
    X_train_pca, y_train, ward_37_labels
)

# AgglomerativeClustering has no native predict() method.
# Validation and test results are intentionally not generated.


# ------------------------------------------------------------
# GAUSSIAN MIXTURE MODEL
# ------------------------------------------------------------

add_result(
    "GMM",
    f"components={best_gmm_n}, covariance=diag",
    "Train",
    X_train_pca, y_train, gmm_labels
)

add_result(
    "GMM",
    f"components={best_gmm_n}, covariance=diag",
    "Validation",
    X_val_pca, y_val, best_gmm.predict(X_val_pca)
)

add_result(
    "GMM",
    f"components={best_gmm_n}, covariance=diag",
    "Test",
    X_test_pca, y_test, gmm_test_labels
)


# ------------------------------------------------------------
# OPTIONAL: ADD RESULTS FROM OTHER CLUSTERING SCRIPTS
# ------------------------------------------------------------
# Add SOM and Bayesian GMM here once their actual labels
# and corresponding feature matrices are available.
#
# Example:
#
# add_result(
#     "SOM",
#     "10x10 grid, PCA=50",
#     "Train",
#     X_train_som_pca, y_train, som_train_clusters
# )
#
# add_result(
#     "SOM",
#     "10x10 grid, PCA=50",
#     "Test",
#     X_test_som_pca, y_test, som_test_clusters
# )
#
# Do not add manually copied metrics as if they were
# recalculated by this script.


# ------------------------------------------------------------
# EXPORT CONSOLIDATED RESULTS
# ------------------------------------------------------------

consolidated_df = pd.DataFrame(consolidated_results)

column_order = [
    "Algorithm",
    "Configuration",
    "Split",
    "Samples",
    "Clusters",
    "Noise Points",
    "Assigned Samples",
    "Coverage",
    "Silhouette",
    "ARI",
    "NMI",
    "Purity"
]

consolidated_df = consolidated_df[column_order]

output_path = (
    f"{RESULTS_DIR}/clustering_consolidated_results.csv"
)

consolidated_df.to_csv(output_path, index=False)

print("\n" + "=" * 80)
print("CONSOLIDATED CLUSTERING RESULTS")
print("=" * 80)

print(consolidated_df.round(4).to_string(index=False))

print(f"\nSaved consolidated results to: {output_path}")
