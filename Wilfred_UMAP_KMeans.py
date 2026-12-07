# -*- coding: utf-8 -*-
"""
Created on Mon Dec  6 11:12:31 2026

@author: mwilf
"""

import hashlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import loadmat
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.model_selection import train_test_split
from umap import UMAP

pd.set_option('display.width', 200)
pd.set_option('display.max_columns', 30)
np.random.seed(42)



data = loadmat('umist_cropped.mat')
print(data.keys())

# facedat has one entry per person. Each entry contains a stack of
# 112 x 92 grayscale images. The third axis indexes that person's images.
# dirnames contains the corresponding person IDs, such as 1a and 1b.
faces = data['facedat']
names = data['dirnames']
print(faces.shape, names.shape)
print(faces[0, 0].shape, faces[0, 0].dtype)

X = []
y = []

# Append each image and its person's numeric label in the same order.
for i in range(faces.shape[1]):
    imgs = faces[0, i]
    for j in range(imgs.shape[2]):
        X.append(imgs[:, :, j])
        y.append(i)

X = np.array(X)
y = np.array(y)
person_ids = [str(n[0]) for n in names[0]]

print('X:', X.shape)
print('y:', y.shape)
print('People:', person_ids)
print('Pixel range:', X.min(), X.max())



# Hash the raw pixel bytes of each image to find exact copies.
# Keep the first copy and apply the same mask to the images and labels.
# Removing duplicates here prevents identical copies crossing splits.
image_hashes = pd.Series(
    [hashlib.md5(image.tobytes()).hexdigest() for image in X]
)
keep_mask = ~image_hashes.duplicated(keep='first').to_numpy()

X_clean = X[keep_mask]
y_clean = y[keep_mask]

print('Exact duplicates removed:', (~keep_mask).sum())
print('Clean images:', X_clean.shape)
print('Clean labels:', y_clean.shape)



# Turn each 112 x 92 image into one row of 10,304 pixel values.
# Divide by 255 to express the grayscale values on a 0 to 1 scale.
X_flat = X_clean.reshape(len(X_clean), -1).astype(np.float32) / 255.0

# Reproduce the group's split. First reserve 30% of the images, then
# divide that portion equally between validation and test.
# Stratification keeps each person's share roughly similar in each set.
X_train, X_temp, y_train, y_temp = train_test_split(
    X_flat, y_clean, test_size=0.30, stratify=y_clean, random_state=42
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
)

print('Training:', X_train.shape)
print('Validation:', X_val.shape)
print('Test:', X_test.shape)




# These settings were selected in the notebook's validation experiments.
# n_components gives us 10 features per image.
# n_neighbors controls how many nearby images inform the embedding.
# min_dist controls how tightly points can pack in the embedding.
umap_model = UMAP(
    n_components=10, n_neighbors=10, min_dist=0.05,
    metric='euclidean', random_state=42, n_jobs=1
)

# Learn the UMAP representation from the training images.
# Then place the held-out test images in the same 10-dimensional space.
Z_train = umap_model.fit_transform(X_train)
Z_test = umap_model.transform(X_test)

print('UMAP training features:', Z_train.shape)
print('UMAP test features:', Z_test.shape)


# The notebook tested several cluster counts. Twenty gave the highest
# validation ARI. K-Means tries 10 centroid initializations.
kmeans = KMeans(n_clusters=20, n_init=10, random_state=42)

# Learn the 20 cluster centres from the training embeddings.
# Then assign each test embedding to its nearest centre.
kmeans.fit(Z_train)
clusters = kmeans.predict(Z_test)


# Use the true test identities to evaluate the assignments.
# Each row is a predicted cluster. Each column is an actual person.
# Include all 20 cluster IDs so an empty test cluster is visible.
composition = pd.crosstab(
    clusters, np.array(person_ids)[y_test],
    rownames=['Cluster'], colnames=['Actual person']
).reindex(index=range(kmeans.n_clusters), columns=person_ids, fill_value=0)

# Overall purity counts the most frequent identity in each cluster,
# adds those counts across clusters, and divides by all test images.
purity = composition.max(axis=1).sum() / len(y_test)
occupied_clusters = (composition.sum(axis=1) > 0).sum()

# ARI measures agreement with the true grouping, adjusted for chance.
# NMI measures how much information the clusters share with the identities.
print(f'\nClusters with test images: {occupied_clusters}/{kmeans.n_clusters}')
print(f'Test ARI: {adjusted_rand_score(y_test, clusters):.3f}')
print(f'Test NMI: {normalized_mutual_info_score(y_test, clusters):.3f}')
print(f'Test purity: {purity:.1%}')

print('\nTest images by cluster')
for cluster_id, person_counts in composition.iterrows():
    size = person_counts.sum()
    if size == 0:
        print(f'Cluster {cluster_id:02d} | No test images')
        continue

    # Show the exact test-image count for each person in this cluster.
    # Per-cluster purity is the largest person count divided by its size.
    members = person_counts[person_counts > 0]
    details = ', '.join(f'{person}={count}' for person, count in members.items())
    cluster_purity = members.max() / size

    print(
        f'Cluster {cluster_id:02d} | Images {size:2d} | '
        f'Purity {cluster_purity:6.1%} | {details}'
    )


# Each dot is one test image. Colour shows the K-Means cluster ID.
# The plot displays two UMAP coordinates. K-Means used all ten.
plt.figure(figsize=(8, 5))
points = plt.scatter(
    Z_test[:, 0], Z_test[:, 1], c=clusters,
    cmap='tab20', vmin=-0.5, vmax=kmeans.n_clusters - 0.5, s=35
)
plt.colorbar(points, label='Cluster ID', ticks=range(kmeans.n_clusters))
plt.title('UMAP + K-Means on test images')
plt.xlabel('UMAP dimension 1')
plt.ylabel('UMAP dimension 2')
plt.tight_layout()
plt.show()

# A darker cell means more images of that person are in the cluster.
# Multiple shaded cells in a row show that the cluster mixes identities.
# Shading down multiple rows in one column shows a person was split.
fig, ax = plt.subplots(figsize=(11, 6))
image = ax.imshow(composition, cmap='Blues', aspect='auto', vmin=0)
ax.set_xticks(range(len(person_ids)), labels=person_ids, rotation=45)
ax.set_yticks(range(kmeans.n_clusters))
ax.set_xlabel('Actual person')
ax.set_ylabel('K-Means cluster')
ax.set_title('Test images per person in each cluster')
fig.colorbar(image, ax=ax, label='Number of test images')
plt.tight_layout()
plt.show()

selected_clusters = [4, 14, 5]
max_faces = 6

fig, axes = plt.subplots(
    len(selected_clusters), max_faces, figsize=(12, 7), squeeze=False
)

for row, cluster_id in enumerate(selected_clusters):
    # Find the test images assigned to this cluster.
    test_indices = np.flatnonzero(clusters == cluster_id)

    for ax in axes[row]:
        ax.axis('off')

    axes[row, 0].text(
        -0.08, 0.5, f'Cluster {cluster_id}',
        transform=axes[row, 0].transAxes,
        ha='right', va='center', fontweight='bold'
    )

    for col, idx in enumerate(test_indices[:max_faces]):
        # Restore the flattened test image to its original 112 x 92 shape.
        face = X_test[idx].reshape(112, 92)
        actual_person = person_ids[y_test[idx]]

        axes[row, col].imshow(face, cmap='gray', vmin=0, vmax=1)
        axes[row, col].set_title(f'Person {actual_person}')

fig.suptitle('Test faces grouped by UMAP + K-Means', fontsize=14)
fig.tight_layout()
plt.show()