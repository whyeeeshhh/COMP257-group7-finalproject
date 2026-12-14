"""
COMP 257 - Group 7 - Final Project
Summary figures for the report: PCA component choice and the final clustering models

- PCA with 10 / 20 / 50 / 100 components: explained variance and reconstructions
- UMAP (same settings as Wilfred_UMAP_KMeans.py) + K-Means, and a 2D PCA vs UMAP plot
- re-fits the clustering settings chosen in clustering_w_pca.py on PCA (95%) features
  K-Means k=19, DBSCAN eps=9 min_samples=3, Ward k=37, GMM 25 components (diag)
- 2D plots of each clustering next to the true identities, plus purity per cluster

Run data_preparation.py first.
"""

import os

os.environ["OMP_NUM_THREADS"] = "2"

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, normalized_mutual_info_score,
                             silhouette_score)
from sklearn.mixture import GaussianMixture

H, W = 112, 92
SEED = 42
OUT_DIR = "results/clustering_summary"
os.makedirs(OUT_DIR, exist_ok=True)

data = np.load("data/processed/umist_split.npz")
X_train, y_train = data["X_train"], data["y_train"]
X_test = data["X_test"]


# PCA - how many components

pca_full = PCA(random_state=SEED).fit(X_train)
cum_var = np.cumsum(pca_full.explained_variance_ratio_)
n_95 = int(np.argmax(cum_var >= 0.95) + 1)

rows = []
for n in (10, 20, 50, 100):
    p = PCA(n_components=n, random_state=SEED).fit(X_train)
    rec = p.inverse_transform(p.transform(X_test))
    rows.append({"components": n, "explained_variance": cum_var[n - 1],
                 "test_reconstruction_mse": float(((X_test - rec) ** 2).mean())})
pca_table = pd.DataFrame(rows)
print(pca_table.round(4))
print("components for 95% variance:", n_95)
pca_table.to_csv(f"{OUT_DIR}/pca_components.csv", index=False)

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(np.arange(1, len(cum_var) + 1), cum_var)
for n in (10, 20, 50, 100):
    ax.scatter(n, cum_var[n - 1], zorder=3)
    ax.annotate(f"{n}: {cum_var[n - 1]:.0%}", (n, cum_var[n - 1]),
                textcoords="offset points", xytext=(6, -12), fontsize=9)
ax.axhline(0.95, color="red", ls="--", lw=1, label=f"95% ({n_95} components)")
ax.set_xlabel("number of components")
ax.set_ylabel("cumulative explained variance")
ax.set_title("PCA explained variance (fit on train)")
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/pca_explained_variance.png", dpi=150)
plt.show()

sample = [0, 20, 40, 60]
fig, axes = plt.subplots(len(sample), 5, figsize=(9, 8))
for r, idx in enumerate(sample):
    axes[r, 0].imshow(X_test[idx].reshape(H, W), cmap="gray")
    axes[r, 0].set_title("original" if r == 0 else "")
    for c, n in enumerate((10, 20, 50, 100), start=1):
        p = PCA(n_components=n, random_state=SEED).fit(X_train)
        axes[r, c].imshow(p.inverse_transform(p.transform(X_test[idx:idx + 1])).reshape(H, W), cmap="gray")
        if r == 0:
            axes[r, c].set_title(f"{n} PCs")
for ax in axes.flat:
    ax.axis("off")
plt.suptitle("test faces rebuilt from different numbers of PCA components")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/pca_reconstructions.png", dpi=150)
plt.show()


# final clustering models on PCA 95%

pca = PCA(n_components=n_95, random_state=SEED).fit(X_train)
Z = pca.transform(X_train)

models = {
    "K-Means (k=19)": KMeans(n_clusters=19, n_init=10, random_state=SEED).fit_predict(Z),
    "DBSCAN (eps=9, min_samples=3)": DBSCAN(eps=9, min_samples=3).fit_predict(Z),
    "Ward hierarchical (k=37)": AgglomerativeClustering(n_clusters=37, linkage="ward").fit_predict(Z),
    "GMM (25 comp., diag)": GaussianMixture(n_components=25, covariance_type="diag",
                                            random_state=SEED).fit(Z).predict(Z),
}


def purity_table(labels, y):
    ct = pd.crosstab(labels, y)
    ct = ct.drop(index=-1, errors="ignore")       # DBSCAN noise is not a cluster
    return pd.DataFrame({
        "size": ct.sum(axis=1),
        "people": (ct > 0).sum(axis=1),
        "main_person": ct.idxmax(axis=1),
        "purity": ct.max(axis=1) / ct.sum(axis=1),
    })


summary = []
purities = {}
for name, labels in models.items():
    keep = labels != -1
    pt = purity_table(labels, y_train)
    purities[name] = pt
    summary.append({
        "model": name,
        "clusters": len(pt),
        "noise": int((~keep).sum()),
        "silhouette": silhouette_score(Z[keep], labels[keep]),
        "ARI": adjusted_rand_score(y_train, labels),
        "NMI": normalized_mutual_info_score(y_train, labels),
        "purity": (pt["purity"] * pt["size"]).sum() / pt["size"].sum(),
        "pure_clusters": int((pt["purity"] == 1).sum()),
    })
summary = pd.DataFrame(summary)
print(summary.round(3).to_string(index=False))
summary.to_csv(f"{OUT_DIR}/final_clustering_summary.csv", index=False)

# 2D view: first two PCs, coloured by cluster, with the true identities for reference
fig, axes = plt.subplots(1, 5, figsize=(24, 4.8))
axes[0].scatter(Z[:, 0], Z[:, 1], c=y_train, cmap="tab20", s=12)
axes[0].set_title("true identities")
for ax, (name, labels) in zip(axes[1:], models.items()):
    noise = labels == -1
    ax.scatter(Z[~noise, 0], Z[~noise, 1], c=labels[~noise], cmap="tab20", s=12)
    if noise.any():
        ax.scatter(Z[noise, 0], Z[noise, 1], c="lightgray", marker="x", s=12, label="noise")
        ax.legend(loc="upper right")
    ax.set_title(name)
for ax in axes:
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/clusters_2d.png", dpi=130)
plt.show()

fig, axes = plt.subplots(1, 4, figsize=(20, 4), sharey=True)
for ax, (name, pt) in zip(axes, purities.items()):
    pt = pt.sort_values("purity", ascending=False)
    ax.bar(range(len(pt)), pt["purity"], color="steelblue")
    ax.axhline((pt["purity"] * pt["size"]).sum() / pt["size"].sum(), color="red", ls="--",
               label="weighted purity")
    ax.set_title(name)
    ax.set_xlabel("cluster (sorted)")
    ax.legend()
axes[0].set_ylabel("purity (share of the main person)")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/cluster_purity.png", dpi=130)
plt.show()

# composition of the most mixed K-Means clusters - which people get merged
km = purities["K-Means (k=19)"].sort_values("purity").head(5)
print("\nleast pure K-Means clusters")
print(km)
km_labels = models["K-Means (k=19)"]
km_comp = pd.crosstab(km_labels, pd.Series(y_train).map(lambda i: f"1{'abcdefghijklmnopqrst'[i]}"))
worst = purities["K-Means (k=19)"].sort_values("purity").index[:5]
worst_comp = km_comp.loc[worst]
worst_comp = worst_comp.loc[:, (worst_comp > 0).any()]
worst_comp.to_csv(f"{OUT_DIR}/kmeans_least_pure_composition.csv")


# UMAP - same settings as Wilfred_UMAP_KMeans.py, plus a 2D version just for plotting

from umap import UMAP

y_test = data["y_test"]
umap10 = UMAP(n_components=10, n_neighbors=10, min_dist=0.05, random_state=SEED, n_jobs=1)
U_train = umap10.fit_transform(X_train)
U_test = umap10.transform(X_test)
umap_km = KMeans(n_clusters=20, n_init=10, random_state=SEED).fit(U_train)
test_clusters = umap_km.predict(U_test)
umap_purity = pd.crosstab(test_clusters, y_test).max(axis=1).sum() / len(y_test)
umap_row = pd.DataFrame([{
    "train ARI": adjusted_rand_score(y_train, umap_km.labels_),
    "test ARI": adjusted_rand_score(y_test, test_clusters),
    "test NMI": normalized_mutual_info_score(y_test, test_clusters),
    "test purity": umap_purity,
}])
print("\nUMAP (10D) + K-Means k=20")
print(umap_row.round(3).to_string(index=False))
umap_row.to_csv(f"{OUT_DIR}/umap_kmeans.csv", index=False)

U2 = UMAP(n_components=2, n_neighbors=10, min_dist=0.05, random_state=SEED, n_jobs=1).fit_transform(X_train)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].scatter(Z[:, 0], Z[:, 1], c=y_train, cmap="tab20", s=12)
axes[0].set_title("PCA (first 2 components)")
axes[1].scatter(U2[:, 0], U2[:, 1], c=y_train, cmap="tab20", s=12)
axes[1].set_title("UMAP (2 components)")
for ax in axes:
    ax.set_xticks([])
    ax.set_yticks([])
plt.suptitle("training images coloured by person")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/pca_vs_umap_2d.png", dpi=150)
plt.show()
