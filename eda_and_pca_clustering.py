"""
COMP 257 - Group 7 - Final Project
Data exploration, PCA, and clustering (K-Means, DBSCAN, hierarchical, GMM)

Script version of COMP257_Group_7_FinalProject.ipynb.
"""

from IPython.display import display

# # UMIST faces - exploring the data
# 
# dataset is the cropped version of UMIST (20 people, faces at different poses going from side profile to frontal). goal here is just to get a feel for it, make the train/val/test split and plot some stuff before doing any actual modelling.


import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
pd.set_option('display.width', 200)
pd.set_option('display.max_columns', 30)
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA

np.random.seed(42)


data = loadmat('umist_cropped.mat')
print(data.keys())


faces = data['facedat']
names = data['dirnames']
print(faces.shape, names.shape)
print(faces[0, 0].shape, faces[0, 0].dtype)


# so `facedat` is a 1x20 cell array (one cell per person) and each cell is 112 x 92 x n_images. `dirnames` is just the folder names (1a, 1b, ...). turning it into a normal X / y setup:


X = []
y = []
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
print('people:', person_ids)
print('pixel range:', X.min(), X.max())


# ## how many pics per person


counts = pd.Series(y).value_counts().sort_index()
counts.index = person_ids
print(counts.describe())

plt.figure(figsize=(10, 4))
plt.bar(counts.index, counts.values, color='steelblue')
plt.axhline(counts.mean(), color='red', ls='--', label=f'mean = {counts.mean():.1f}')
plt.xlabel('person')
plt.ylabel('# images')
plt.title('images per person')
plt.legend()
plt.show()


# not balanced at all, 1s has 48 images and some only have 19. something to keep in mind for the split (stratify) and maybe for the metric later.

# ## looking at the faces


# first image of every person
fig, axes = plt.subplots(2, 10, figsize=(15, 4))
for i, ax in enumerate(axes.flat):
    idx = np.where(y == i)[0][0]
    ax.imshow(X[idx], cmap='gray')
    ax.set_title(person_ids[i])
    ax.axis('off')
plt.suptitle('one image per person')
plt.show()


# all the pics of one person, to see the pose change
p = 0
idxs = np.where(y == p)[0]
ncols = 10
nrows = int(np.ceil(len(idxs) / ncols))

fig, axes = plt.subplots(nrows, ncols, figsize=(15, 1.9 * nrows))
for ax in axes.flat:
    ax.axis('off')
for k, idx in enumerate(idxs):
    axes.flat[k].imshow(X[idx], cmap='gray')
plt.suptitle(f'all {len(idxs)} images of person {person_ids[p]}')
plt.show()


# images seem to be ordered from profile -> frontal, so taking the first n of each person as train would be a bad idea (test set would be all one pose). random split it is.

# ## pixel stuff


mean_face = X.mean(axis=0)
std_face = X.std(axis=0)

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
axes[0].imshow(mean_face, cmap='gray')
axes[0].set_title('mean face')
axes[1].imshow(std_face, cmap='hot')
axes[1].set_title('std per pixel')
axes[2].hist(X.ravel(), bins=50, color='gray')
axes[2].set_title('pixel intensity histogram')
axes[0].axis('off')
axes[1].axis('off')
plt.tight_layout()
plt.show()


# ### what the pixel intensity histogram actually shows
# 
# the histogram above takes every pixel of every image (575 x 112 x 92, about 5.9M values), ignores *where* the pixel is, and counts how many pixels have each grayscale value (0 = black, 255 = white). so it describes the brightness / contrast of the dataset as a whole, it says nothing about who is in the picture.
# 
# what we can read from it:
# - values go from 1 to 239, so nothing is clipped at pure black or pure white (no badly over/under exposed shots)
# - the peak on the dark side (~15-45) is hair and shadows
# - the wide middle part is the face itself (skin)
# - the tail on the right (~150+) is mostly the light background behind the heads, plus highlights on the face
# 
# checking that by colouring the pixels of a few images by which part of the histogram they fall in:


dark_thr, bright_thr = 45, 150

sample = [np.where(y == p)[0][0] for p in [0, 5, 12, 18]]
fig, axes = plt.subplots(2, 4, figsize=(14, 6))
for k, idx in enumerate(sample):
    img = X[idx]
    regions = np.digitize(img, [dark_thr, bright_thr])   # 0 = dark, 1 = mid, 2 = bright
    axes[0, k].imshow(img, cmap='gray')
    axes[0, k].set_title(person_ids[y[idx]])
    axes[1, k].imshow(regions, cmap='viridis', vmin=0, vmax=2)
    axes[1, k].set_title('dark / mid / bright')
for ax in axes.flat:
    ax.axis('off')
plt.tight_layout()
plt.show()

vals = X.ravel()
print(f'dark (< {dark_thr}):   {(vals < dark_thr).mean():.1%}')
print(f'mid:           {((vals >= dark_thr) & (vals <= bright_thr)).mean():.1%}')
print(f'bright (> {bright_thr}): {(vals > bright_thr).mean():.1%}')


# yellow (bright) is the background and highlights, purple (dark) is hair, teal is skin. so the histogram is mostly a mix of hair vs skin vs background, and how much of each depends a lot on the pose (side views show more hair, frontal views more skin).

# the histogram also looks jagged (spikes and dips next to each other). counting each gray value on its own shows why:


px_counts = np.bincount(X.ravel(), minlength=256)
print(px_counts[20:50])
print('unused values between 1 and 239:', [v for v in range(1, 240) if px_counts[v] == 0])


# roughly every 7th gray value is almost never used and some values show up about twice as often as their neighbours. that pattern is what you get when 8-bit images are contrast stretched / rescaled during preprocessing - some levels get skipped and others get merged. it's a property of how the dataset was made, not a problem for the models.


# same histogram split by person, to see if some people were shot under different lighting
fig, ax = plt.subplots(figsize=(10, 4))
for p in range(20):
    ax.hist(X[y == p].ravel(), bins=60, histtype='step', density=True, alpha=0.6,
            color='red' if p == 0 else 'gray', lw=2 if p == 0 else 1)
ax.set_xlabel('pixel value')
ax.set_ylabel('density')
ax.set_title('pixel intensity histogram per person (1a in red)')
plt.show()


# most people have a similar shape, 1a is shifted to the right (brighter) with a spike near 235 from a very white background. this is one reason to scale pixels (/255) and maybe standardise later, so the model doesn't pick up on lighting instead of the face.


# avg brightness per person, just to check nobody is way darker/brighter
brightness = pd.DataFrame({'person': [person_ids[i] for i in y],
                           'mean_px': X.reshape(len(X), -1).mean(axis=1)})
brightness.boxplot(column='mean_px', by='person', figsize=(12, 4), grid=False)
plt.suptitle('')
plt.title('mean pixel value per image, by person')
plt.ylabel('mean pixel value')
plt.show()


# ## outliers
# 
# two ways of looking for images that don't fit:
# 1. simple per image stats - mean brightness and contrast (std of the pixels). z-score > 3 = flagged, both against the whole dataset and against the same person's other pics
# 2. PCA reconstruction error - keep the components that explain 95% of the variance and rebuild every image from them. images that look unlike the rest rebuild badly
# 
# PCA here is fit on all images since it's only for EDA, the PCA used for modelling further down is still fit on train only.


stats = pd.DataFrame({
    'person': [person_ids[i] for i in y],
    'mean_px': X.reshape(len(X), -1).mean(axis=1),
    'std_px': X.reshape(len(X), -1).std(axis=1),
})

z_global = (stats[['mean_px', 'std_px']] - stats[['mean_px', 'std_px']].mean()) / stats[['mean_px', 'std_px']].std()
z_person = stats.groupby('person')[['mean_px', 'std_px']].transform(lambda s: (s - s.mean()) / s.std())

stats['global_out'] = (z_global.abs() > 3).any(axis=1)
stats['person_out'] = (z_person.abs() > 3).any(axis=1)

print('flagged vs whole dataset:', stats['global_out'].sum())
print(stats[stats['global_out']].groupby('person').size())
print('\nflagged vs own person:', stats['person_out'].sum())
print(stats[stats['person_out']])

plt.figure(figsize=(8, 5))
plt.scatter(stats['mean_px'], stats['std_px'], s=12, c='lightgray', label='normal')
g = stats[stats['global_out']]
plt.scatter(g['mean_px'], g['std_px'], s=20, c='red', label='outlier (global)')
p = stats[stats['person_out']]
plt.scatter(p['mean_px'], p['std_px'], s=60, facecolors='none', edgecolors='blue', label='outlier (within person)')
plt.xlabel('mean pixel value (brightness)')
plt.ylabel('pixel std (contrast)')
plt.title('per image brightness vs contrast')
plt.legend()
plt.show()


flagged = stats.index[stats['global_out'] | stats['person_out']]
ncols = 8
nrows = int(np.ceil(len(flagged) / ncols))
fig, axes = plt.subplots(nrows, ncols, figsize=(15, 2.4 * nrows))
for ax in axes.flat:
    ax.axis('off')
for k, idx in enumerate(flagged):
    axes.flat[k].imshow(X[idx], cmap='gray', vmin=0, vmax=255)
    axes.flat[k].set_title(f'{idx} ({person_ids[y[idx]]})', fontsize=9)
plt.suptitle('images flagged by brightness / contrast')
plt.show()


X_all = X.reshape(len(X), -1) / 255.0
pca_eda = PCA(n_components=0.95).fit(X_all)
recon = pca_eda.inverse_transform(pca_eda.transform(X_all))
recon_err = ((X_all - recon) ** 2).mean(axis=1)

q1, q3 = np.percentile(recon_err, [25, 75])
err_thr = q3 + 1.5 * (q3 - q1)
recon_out = np.where(recon_err > err_thr)[0]
print('components kept:', pca_eda.n_components_)
print('threshold (Q3 + 1.5 IQR):', round(err_thr, 5))
print('flagged:', list(recon_out), [person_ids[y[i]] for i in recon_out])

plt.figure(figsize=(9, 3.5))
plt.plot(np.sort(recon_err), '.', ms=3)
plt.axhline(err_thr, color='red', ls='--', label='Q3 + 1.5 IQR')
plt.xlabel('images (sorted)')
plt.ylabel('reconstruction MSE')
plt.title('PCA reconstruction error')
plt.legend()
plt.show()

worst = np.argsort(recon_err)[::-1][:6]
fig, axes = plt.subplots(2, 6, figsize=(14, 5))
for k, idx in enumerate(worst):
    axes[0, k].imshow(X[idx], cmap='gray')
    axes[0, k].set_title(f'{idx} ({person_ids[y[idx]]})')
    axes[1, k].imshow(recon[idx].reshape(112, 92), cmap='gray')
    axes[1, k].set_title(f'err {recon_err[idx]:.4f}')
for ax in axes.flat:
    ax.axis('off')
plt.suptitle('worst reconstructed images (top) and their reconstruction (bottom)')
plt.show()


# what came out of it:
# - **13 images of 1a (23-35)** are way brighter than everything else. looking at them they are just the frontal shots of 1a taken with more light, nothing wrong with them. they only stand out against the whole dataset, not against 1a itself
# - **332 (1l) and 574 (1t)** are unusual compared to their own person. both are the last (most frontal) image of that person, so it's the pose and background that change, the image itself is fine
# - **PCA reconstruction** flags 4 images (60, 430, 458, 459). all are people with glasses, the reflections on the lenses are hard to rebuild from the main components. 458 also has a thin black line along the top edge, looks like a cropping artifact
# 
# none of these are broken or mislabelled, they are real variation (lighting, pose, glasses) that the model should learn to handle, so **keeping all of them**. removing them would also take out most of the frontal / bright examples for those people.

# ## duplicates / similar images
# 
# first exact duplicates (byte for byte the same array) using a hash of each image. then near duplicates: correlation between every pair of images (1 = identical up to brightness/contrast). within a person the pics are frames of the head turning, so neighbouring frames are expected to be very similar. the main things to check are:
# - are any images repeated (would leak between train and test)
# - are any images of *different* people almost the same (would point to a labelling mistake)


import hashlib

hashes = pd.Series([hashlib.md5(img.tobytes()).hexdigest() for img in X])
dup_mask = hashes.duplicated(keep='first')
dup_groups = hashes[hashes.duplicated(keep=False)].groupby(hashes).groups

print('exact duplicate images:', dup_mask.sum())
print('people with duplicates:', sorted({person_ids[y[i]] for i in np.where(dup_mask)[0]}))
pairs = [list(v) for v in dup_groups.values()]
print('duplicate pairs (index):', pairs)


fig, axes = plt.subplots(2, len(pairs), figsize=(1.5 * len(pairs), 4))
for k, (a, b) in enumerate(pairs):
    axes[0, k].imshow(X[a], cmap='gray')
    axes[0, k].set_title(str(a), fontsize=9)
    axes[1, k].imshow(X[b], cmap='gray')
    axes[1, k].set_title(str(b), fontsize=9)
for ax in axes.flat:
    ax.axis('off')
plt.suptitle('exact duplicates (top and bottom are identical)')
plt.show()


# pearson correlation between all pairs
F = X.reshape(len(X), -1).astype(np.float64)
F = (F - F.mean(axis=1, keepdims=True)) / F.std(axis=1, keepdims=True)
corr = F @ F.T / F.shape[1]
np.fill_diagonal(corr, np.nan)

iu = np.triu_indices(len(X), k=1)
pair_corr = corr[iu]
same_person = y[iu[0]] == y[iu[1]]

plt.figure(figsize=(9, 4))
plt.hist(pair_corr[same_person], bins=80, alpha=0.6, density=True, label='same person')
plt.hist(pair_corr[~same_person], bins=80, alpha=0.6, density=True, label='different people')
plt.xlabel('correlation between two images')
plt.ylabel('density')
plt.title('how similar are image pairs')
plt.legend()
plt.show()

for t in [1.0, 0.99, 0.98, 0.95]:
    m = pair_corr >= t - 1e-9
    print(f'pairs with corr >= {t}: {m.sum():4d}   (different people: {(m & ~same_person).sum()})')
print('\nhighest corr between two different people:', round(np.nanmax(pair_corr[~same_person]), 3))


def show_pairs(idx_pairs, title):
    fig, axes = plt.subplots(2, len(idx_pairs), figsize=(2 * len(idx_pairs), 5))
    for k, (a, b) in enumerate(idx_pairs):
        axes[0, k].imshow(X[a], cmap='gray')
        axes[0, k].set_title(f'{a} ({person_ids[y[a]]})', fontsize=9)
        axes[1, k].imshow(X[b], cmap='gray')
        axes[1, k].set_title(f'{b} ({person_ids[y[b]]})\nr={corr[a, b]:.3f}', fontsize=9)
    for ax in axes.flat:
        ax.axis('off')
    plt.suptitle(title)
    plt.show()

# most similar non-identical pairs (same person)
order = np.argsort(pair_corr)[::-1]
near = [(iu[0][k], iu[1][k]) for k in order if pair_corr[k] < 0.9999][:7]
show_pairs(near, 'most similar non identical pairs')

# most similar pairs of different people
diff_order = [k for k in order if not same_person[k]][:7]
show_pairs([(iu[0][k], iu[1][k]) for k in diff_order], 'most similar pairs of different people')


# what came out of it:
# - **10 exact duplicates, all in person 1b** - images 63-72 are copies of 42-61. 1b goes from 35 to 25 real images. these have to go before splitting, otherwise the same picture can end up in train and test and the test score is inflated
# - after that, the most similar pairs (r around 0.98-0.99) are always **consecutive frames of the same person** - the head only moved a few degrees. this is how the dataset was recorded, so they stay
# - **no near duplicates between different people** - the highest correlation across people is 0.84 vs up to 0.99 within a person. the closest cross person pairs are all side profiles (same pose, similar dark hair), so the side view is going to be the hardest for telling people apart
# - the histogram shows same person pairs are much more similar than different people pairs, but the two overlap a lot (pose changes a face more than identity does), which matches the PCA plot further down


keep = ~dup_mask.values
X, y = X[keep], y[keep]
print('removed', (~keep).sum(), 'duplicates ->', X.shape)
print('1b now has', (y == person_ids.index('1b')).sum(), 'images')


# ## train / val / test split
# 
# going with 70/15/15. stratified so every person shows up in all 3 sets in roughly the same proportion. doing it in 2 steps since sklearn only splits in two.


X_flat = X.reshape(len(X), -1).astype(np.float32) / 255.0

X_train, X_tmp, y_train, y_tmp = train_test_split(
    X_flat, y, test_size=0.3, stratify=y, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(
    X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=42)

print('train:', X_train.shape, ' val:', X_val.shape, ' test:', X_test.shape)


# check every person is in every split
split_counts = pd.DataFrame({
    'train': np.bincount(y_train, minlength=20),
    'val': np.bincount(y_val, minlength=20),
    'test': np.bincount(y_test, minlength=20),
}, index=person_ids)
print(split_counts.T)
print('\nmin per split:', split_counts.min().to_dict())

split_counts.plot(kind='bar', stacked=True, figsize=(11, 4), color=['#4c72b0', '#dd8452', '#55a868'])
plt.ylabel('# images')
plt.title('split per person')
plt.xticks(rotation=0)
plt.show()


# near duplicate check across splits: for each val/test image, the closest train image
def max_corr_to_train(A):
    A = (A - A.mean(axis=1, keepdims=True)) / A.std(axis=1, keepdims=True)
    T = (X_train - X_train.mean(axis=1, keepdims=True)) / X_train.std(axis=1, keepdims=True)
    return (A @ T.T / A.shape[1]).max(axis=1)

val_nn = max_corr_to_train(X_val)
test_nn = max_corr_to_train(X_test)
print('exact copies of train in val/test:', (val_nn > 0.9999).sum() + (test_nn > 0.9999).sum())
print('test images with a train image at corr > 0.97:', (test_nn > 0.97).sum(), '/', len(test_nn))
print('median closest-train corr (test):', round(np.median(test_nn), 3))


# no exact copies left across the splits. some test images still have a neighbouring frame in train (corr > 0.97), that's expected with a random split on this kind of data, but worth remembering that the test accuracy might be a bit optimistic because of it.


np.savez_compressed(
    "data/processed/umist_split.npz",
    X_train=X_train,
    X_val=X_val,
    X_test=X_test,
    y_train=y_train,
    y_val=y_val,
    y_test=y_test
)


# ## quick PCA
# 
# fitting only on train (dont want to leak val/test into it). mostly to see how compressible the images are + the classic eigenfaces plot.


pca = PCA().fit(X_train)
cum_var = np.cumsum(pca.explained_variance_ratio_)

for t in [0.8, 0.9, 0.95]:
    print(f'{int(t*100)}% variance -> {np.argmax(cum_var >= t) + 1} components')

plt.figure(figsize=(7, 4))
plt.plot(cum_var)
plt.axhline(0.95, color='red', ls='--', lw=1)
plt.xlabel('# components')
plt.ylabel('cumulative explained variance')
plt.title('PCA on train set')
plt.grid(alpha=0.3)
plt.show()


fig, axes = plt.subplots(2, 6, figsize=(13, 5))
for i, ax in enumerate(axes.flat):
    ax.imshow(pca.components_[i].reshape(112, 92), cmap='gray')
    ax.set_title(f'PC {i+1}')
    ax.axis('off')
plt.suptitle('first 12 eigenfaces')
plt.show()


Z = pca.transform(X_train)[:, :2]

plt.figure(figsize=(8, 6))
sc = plt.scatter(Z[:, 0], Z[:, 1], c=y_train, cmap='tab20', s=18)
plt.colorbar(sc, label='person idx')
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.title('train set in first 2 PCs')
plt.show()


# ## notes
# 
# - 575 images, 20 people, 112x92 grayscale. 10 exact duplicates found in 1b and removed -> 565 images
# - classes are imbalanced (19 to 48 per person) so used stratified split
# - pixel histogram = how bright the pixels are over the whole dataset (dark = hair, middle = skin, bright = background). no clipping, but lighting is not the same for everyone (1a is brighter), so pixels are scaled to 0-1
# - outliers (brightness / contrast z-score and PCA reconstruction error) are real variation - bright frontal shots, glasses reflections - not bad data, so they're kept
# - no near duplicates between different people, so labels look ok. neighbouring frames of the same person are very similar, so test results may be slightly optimistic
# - images go from side view to front view inside each person, so random split is needed
# - in the 2D PCA plot each person kind of forms a curved trail, which is basically the pose going from profile to frontal. so the first PCs capture pose more than identity, people overlap a lot in the middle. will need more components or something like LDA on top for classification

# ## PCA Dimensionality Reduction for clustering algorithms


n_components_95 = np.argmax(cum_var >= 0.95) + 1
print(f"Number of components: {n_components_95}")

# Transform all datasets using the existing PCA model
X_train_pca = pca.transform(X_train)[:, :n_components_95]
X_val_pca = pca.transform(X_val)[:, :n_components_95]
X_test_pca = pca.transform(X_test)[:, :n_components_95]

print(f"Training: {X_train_pca.shape}")
print(f"Validation: {X_val_pca.shape}")
print(f"Testing: {X_test_pca.shape}")


# ## K-Means clustering


from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    adjusted_rand_score,
    normalized_mutual_info_score
)

# Initialize K-Means
kmeans = KMeans(n_clusters=20,random_state=42, n_init=10)

# Train K-Means using training data
kmeans.fit(X_train_pca)

# Predict clusters
kmeans_train_clusters = kmeans.predict(X_train_pca)
kmeans_val_clusters = kmeans.predict(X_val_pca)
kmeans_test_clusters = kmeans.predict(X_test_pca)

# Evaluate clustering
print("\nK-Means Results")

print("Number of clusters:", kmeans.n_clusters)

print("Training Silhouette Score:",
      silhouette_score(X_train_pca, kmeans_train_clusters))

print("Validation Silhouette Score:",
      silhouette_score(X_val_pca, kmeans_val_clusters))

print("Testing Silhouette Score:",
      silhouette_score(X_test_pca, kmeans_test_clusters))

print("Testing Adjusted Rand Index:",
      adjusted_rand_score(y_test, kmeans_test_clusters))

print("Testing Normalized Mutual Information:", normalized_mutual_info_score(y_test, kmeans_test_clusters))


## K-MEANS CLUSTER VISUALIZATION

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
plt.title("UMIST Dataset - K-Means Clustering")
plt.colorbar(scatter, label="Cluster")
plt.grid()
plt.tight_layout()
plt.show()


## Cluster vs actual identity

comparison = pd.crosstab(
    y_test,
    kmeans_test_clusters,
    rownames=['Actual Identity'],
    colnames=['Predicted Cluster']
)

plt.figure(figsize=(12, 8))
plt.imshow(comparison, aspect='auto', cmap='Blues')
plt.colorbar(label='Number of images')
plt.xlabel('Predicted Cluster')
plt.ylabel('Actual Identity')
plt.title('K-Means: Cluster vs Actual Identity')
plt.show()


# K-MEANS - FIND OPTIMAL K
silhouette_scores = []
k_values = range(2, 21)
for k in k_values:
    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )
    clusters = model.fit_predict(X_train_pca)
    score = silhouette_score(
        X_train_pca,
        clusters
    )
    silhouette_scores.append(score)
    print(f"K = {k}, Silhouette Score = {score:.4f}")


# Visualize results
plt.figure(figsize=(9, 5))

plt.plot(
    k_values,
    silhouette_scores,
    marker='o'
)

plt.xlabel("Number of Clusters (K)")
plt.ylabel("Silhouette Score")
plt.title("K-Means - Optimal Number of Clusters")
plt.xticks(list(k_values))
plt.grid()
plt.show()


import pandas as pd

cluster_comparison = pd.crosstab(
    pd.Series(y_test, name="Actual Identity"),
    pd.Series(kmeans_test_clusters, name="K-Means Cluster")
)

print("\nCluster vs Actual Identity")
print(cluster_comparison)


import seaborn as sns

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


# ## DBSCAN CLUSTERING


from sklearn.cluster import DBSCAN
from sklearn.metrics import (
    silhouette_score,
    adjusted_rand_score,
    normalized_mutual_info_score
)

# Initialize DBSCAN
dbscan = DBSCAN(eps=5, min_samples=5)

# Fit DBSCAN on training data
dbscan_train_clusters = dbscan.fit_predict(X_train_pca)

# Evaluate training clusters
print("\nDBSCAN Results")

n_clusters = len(set(dbscan_train_clusters) - {-1})
n_noise = list(dbscan_train_clusters).count(-1)

print("Number of clusters:", n_clusters)
print("Number of noise points:", n_noise)

if n_clusters >= 2:
    print("Training Silhouette Score:",
          silhouette_score(X_train_pca, dbscan_train_clusters))
else:
    print("Silhouette Score: Cannot be calculated")

print("Training Adjusted Rand Index:",
      adjusted_rand_score(y_train, dbscan_train_clusters))

print("Training Normalized Mutual Information:",
      normalized_mutual_info_score(y_train, dbscan_train_clusters))


eps_values = [2, 5, 10, 15, 20, 25, 30]
for eps in eps_values:
    model = DBSCAN(eps=eps, min_samples=5)
    clusters = model.fit_predict(X_train_pca)
    n_clusters = len(set(clusters) - {-1})
    n_noise = np.sum(clusters == -1)
    print(
        f"eps={eps} | "
        f"Clusters={n_clusters} | "
        f"Noise={n_noise}"
    )


from sklearn.neighbors import NearestNeighbors

# Use min_samples = 5
neighbors = NearestNeighbors(n_neighbors=5)
neighbors.fit(X_train_pca)
distances, indices = neighbors.kneighbors(X_train_pca)
# Extract distance to the 5th nearest neighbour
k_distances = np.sort(distances[:, 4])

# Plot sorted distances
plt.figure(figsize=(10, 6))
plt.plot(k_distances)
plt.xlabel("Data Points (Sorted)")
plt.ylabel("Distance to 5th Nearest Neighbour")
plt.title("DBSCAN - K-Distance Plot")

plt.grid()
plt.tight_layout()
plt.show()


# DBSCAN - EPSILON EXPERIMENT
eps_values = [80, 85, 90, 95, 100, 105, 110]
for eps in eps_values:
    model = DBSCAN(eps=eps,min_samples=5)
    clusters = model.fit_predict(X_train_pca)
    n_clusters = len(set(clusters) - {-1})
    n_noise = np.sum(clusters == -1)
    print(
        f"eps={eps} | "
        f"Clusters={n_clusters} | "
        f"Noise={n_noise}"
    )


## DBSCAN - min_samples experiment
eps_values = [75, 80, 85, 90]
min_samples_values = [3, 5, 8, 10]
for min_samples in min_samples_values:
    for eps in eps_values:
        model = DBSCAN(
            eps=eps,
            min_samples=min_samples
        )
        clusters = model.fit_predict(X_train_pca)
        n_clusters = len(set(clusters) - {-1})
        n_noise = np.sum(clusters == -1)
        print(
            f"eps={eps} | "
            f"min_samples={min_samples} | "
            f"Clusters={n_clusters} | "
            f"Noise={n_noise}"
        )


## DBSCAN - full parameter comparison

eps_values = [75, 80, 85, 90]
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

        # Calculate silhouette without noise points
        non_noise = clusters != -1

        valid_clusters = clusters[non_noise]
        valid_data = X_train_pca[non_noise]

        if len(set(valid_clusters)) >= 2:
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

print("DBSCAN Parameter Comparison")
print(dbscan_results_df.round(4).to_string(index=False))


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

        if len(set(valid_clusters)) >= 2:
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


# ## HIERARCHIAL CLUSTERING


from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import (
    silhouette_score,
    adjusted_rand_score,
    normalized_mutual_info_score
)

# experimenting with multiple linkages to find the optimal clusters
linkage_methods = ["ward", "complete", "average", "single"]
hierarchical_results = []

for linkage in linkage_methods:
    model = AgglomerativeClustering(
        n_clusters=20,
        linkage=linkage
    )

    labels = model.fit_predict(X_train_pca)
    silhouette = silhouette_score(X_train_pca, labels)
    ari = adjusted_rand_score(y_train, labels)
    nmi = normalized_mutual_info_score(y_train, labels)

    hierarchical_results.append({
        "Linkage": linkage,
        "Clusters": len(set(labels)),
        "Silhouette": silhouette,
        "ARI": ari,
        "NMI": nmi
    })

    print(f"\nLinkage: {linkage}")
    print(f"Silhouette Score: {silhouette:.4f}")
    print(f"ARI: {ari:.4f}")
    print(f"NMI: {nmi:.4f}")


hierarchical_df = pd.DataFrame(hierarchical_results)

hierarchical_df.sort_values(
    by="ARI",
    ascending=False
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
display(ward_cluster_df)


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
display(ward_cluster_df)


from scipy.cluster.hierarchy import linkage, dendrogram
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
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering

# K-Means: 20 clusters
kmeans = KMeans(
    n_clusters=20,
    random_state=42,
    n_init=10
)
kmeans_labels = kmeans.fit_predict(X_train_pca)

# DBSCAN: selected parameters
dbscan = DBSCAN(
    eps=9,
    min_samples=3
)
dbscan_labels = dbscan.fit_predict(X_train_pca)

# Ward Hierarchical: 37 clusters
ward = AgglomerativeClustering(
    n_clusters=37,
    linkage="ward"
)
ward_labels = ward.fit_predict(X_train_pca)

print("K-Means clusters:", len(set(kmeans_labels)))
print("DBSCAN clusters:", len(set(dbscan_labels)) - (1 if -1 in dbscan_labels else 0))
print("DBSCAN noise points:", np.sum(dbscan_labels == -1))
print("Ward clusters:", len(set(ward_labels)))


import matplotlib.pyplot as plt
import numpy as np

# First two PCA components, for visualization only
X_train_2d = X_train_pca[:, :2]

# Store clustering results
clustering_results = {
    "K-Means (20 Clusters)": kmeans_labels,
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
    "pca_clustering_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


def analyse_cluster_composition(labels, true_labels, method):

    # Create composition table
    composition = pd.crosstab(
        pd.Series(labels, name="Cluster"),
        pd.Series(true_labels, name="Actual Person")
    )

    # Calculate cluster statistics
    summary = composition.copy()
    summary["Total Images"] = composition.sum(axis=1)
    summary["Dominant Person"] = composition.idxmax(axis=1)
    summary["Dominant Count"] = composition.max(axis=1)
    summary["Cluster Purity"] = (
        summary["Dominant Count"] / summary["Total Images"]
    )

    # Keep noise separate for DBSCAN
    if -1 in composition.index:
        summary = summary.rename(index={-1: "Noise"})

    print(f"\n{'=' * 65}")
    print(method)
    print("=" * 65)
    print("\nCluster Composition:")
    print(composition.to_string())
    print("\nCluster Purity Summary:")
    print(
        summary[
            ["Total Images", "Dominant Person", "Cluster Purity"]
        ].round(4).to_string()
    )

    return composition, summary


# K-Means
kmeans_composition, kmeans_summary = analyse_cluster_composition(
    kmeans_labels,
    y_train,
    "K-Means"
)

# DBSCAN
dbscan_composition, dbscan_summary = analyse_cluster_composition(
    dbscan_labels,
    y_train,
    "DBSCAN"
)

# Ward
ward_composition, ward_summary = analyse_cluster_composition(
    ward_labels,
    y_train,
    "Ward Hierarchical"
)


def calculate_purity(labels, true_labels, method):

    labels = np.asarray(labels)
    true_labels = np.asarray(true_labels)

    # Exclude DBSCAN noise from assigned-cluster purity
    if method == "DBSCAN":
        assigned_mask = labels != -1
        assigned_labels = labels[assigned_mask]
        assigned_true = true_labels[assigned_mask]
    else:
        assigned_labels = labels
        assigned_true = true_labels

    composition = pd.crosstab(
        pd.Series(assigned_labels),
        pd.Series(assigned_true)
    )

    # Sum the dominant identity count in each cluster
    purity = composition.max(axis=1).sum() / composition.to_numpy().sum()

    coverage = len(assigned_labels) / len(labels)

    print(f"\n{method}")
    print("-" * 40)
    print(f"Overall Purity: {purity:.4f}")
    print(f"Assigned Samples: {len(assigned_labels)} / {len(labels)}")
    print(f"Coverage: {coverage:.2%}")

    if method == "DBSCAN":
        print(f"Noise Samples: {np.sum(labels == -1)}")

    return purity, coverage


kmeans_purity, kmeans_coverage = calculate_purity(
    kmeans_labels, y_train, "K-Means"
)

dbscan_purity, dbscan_coverage = calculate_purity(
    dbscan_labels, y_train, "DBSCAN"
)

ward_purity, ward_coverage = calculate_purity(
    ward_labels, y_train, "Ward Hierarchical"
)


purity_comparison = pd.DataFrame({
    "Method": ["K-Means", "DBSCAN", "Ward Hierarchical"],
    "Number of Clusters": [
        len(np.unique(kmeans_labels)),
        len(set(dbscan_labels)) - (1 if -1 in dbscan_labels else 0),
        len(np.unique(ward_labels))
    ],
    "Purity": [
        kmeans_purity,
        dbscan_purity,
        ward_purity
    ],
    "Coverage": [
        kmeans_coverage,
        dbscan_coverage,
        ward_coverage
    ]
})

print(purity_comparison.round(4).to_string(index=False))


kmeans_composition.to_csv("kmeans_cluster_composition.csv")
dbscan_composition.to_csv("dbscan_cluster_composition.csv")
ward_composition.to_csv("ward_cluster_composition.csv")

purity_comparison.to_csv("clustering_purity_comparison.csv", index=False)


# Use the labels from your existing training clustering experiments.
# Adjust variable names if yours are different.

kmeans_labels_plot = kmeans.labels_
dbscan_labels_plot = dbscan.labels_
ward_labels_plot = ward_37_labels

X_pca_2d = X_train_pca[:, :2]

print("PCA visualization shape:", X_pca_2d.shape)
print("K-Means labels:", len(kmeans_labels_plot))
print("DBSCAN labels:", len(dbscan_labels_plot))
print("Ward labels:", len(ward_labels_plot))


import numpy as np
import matplotlib.pyplot as plt
import math

# Reshape normalized training images back to 112 x 92
X_train_images = X_train.reshape(-1, 112, 92)

def display_cluster_faces(X_images, true_labels, cluster_labels,
                          method_name, max_faces=None):

    unique_clusters = np.unique(cluster_labels)

    for cluster in unique_clusters:

        # Find images belonging to this cluster
        indices = np.where(cluster_labels == cluster)[0]

        # Optionally limit the number of displayed faces
        if max_faces is not None:
            indices = indices[:max_faces]

        n_faces = len(indices)
        cols = min(6, n_faces)
        rows = math.ceil(n_faces / cols)

        fig, axes = plt.subplots(
            rows, cols,
            figsize=(cols * 2, rows * 2.5),
            squeeze=False
        )

        for ax, idx in zip(axes.flat, indices):

            ax.imshow(X_images[idx], cmap="gray")
            ax.set_title(f"Person: {true_labels[idx]}", fontsize=9)
            ax.axis("off")

        # Hide unused subplot positions
        for ax in axes.flat[n_faces:]:
            ax.axis("off")

        cluster_name = "Noise" if cluster == -1 else f"Cluster {cluster}"

        fig.suptitle(
            f"{method_name} - {cluster_name} ({len(np.where(cluster_labels == cluster)[0])} faces)",
            fontsize=13
        )

        plt.tight_layout()
        plt.show()


display_cluster_faces(
    X_train_images,
    y_train,
    kmeans_labels,
    "K-Means"
)


display_cluster_faces(
    X_train_images,
    y_train,
    dbscan_labels,
    "DBSCAN"
)


display_cluster_faces(
    X_train_images,
    y_train,
    ward_labels,
    "Ward Hierarchical"
)


# ## Gaussian Mixture Models


from sklearn.mixture import GaussianMixture, BayesianGaussianMixture
from sklearn.metrics import (
    silhouette_score,
    adjusted_rand_score,
    normalized_mutual_info_score
)


def evaluate_clustering(X, true_labels, predicted_labels):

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
    labels = gmm.predict(X_train_pca)
    metrics = evaluate_clustering(
        X_train_pca,
        y_train,
        labels
    )
    metrics["Requested Components"] = n
    gmm_results.append(metrics)
    gmm_models[n] = (gmm, labels)

gmm_results_df = pd.DataFrame(gmm_results)
gmm_results_df = gmm_results_df[
    ["Requested Components", "Clusters",
     "Silhouette", "ARI", "NMI"]
]

print("GMM Results:")
display(gmm_results_df.round(4))


bgmm_components = [20, 30, 37, 40]
bgmm_results = []
bgmm_models = {}

for n in bgmm_components:
    bgmm = BayesianGaussianMixture(
        n_components=n,
        covariance_type="diag",
        weight_concentration_prior_type="dirichlet_process",
        weight_concentration_prior=0.01,
        max_iter=500,
        reg_covar=1e-5,
        random_state=42
    )

    bgmm.fit(X_train_pca)
    labels = bgmm.predict(X_train_pca)
    metrics = evaluate_clustering(
        X_train_pca,
        y_train,
        labels
    )
    metrics["Maximum Components"] = n
    metrics["Active Components"] = np.sum(bgmm.weights_ > 0.01)
    bgmm_results.append(metrics)
    bgmm_models[n] = (bgmm, labels)

bgmm_results_df = pd.DataFrame(bgmm_results)
bgmm_results_df = bgmm_results_df[
    ["Maximum Components", "Clusters", "Active Components",
     "Silhouette", "ARI", "NMI"]
]

print("BGMM Results:")
display(bgmm_results_df.round(4))


gmm_comparison = gmm_results_df.copy()
gmm_comparison["Algorithm"] = "GMM"
gmm_comparison["Configuration"] = (
    gmm_comparison["Requested Components"]
)

bgmm_comparison = bgmm_results_df.copy()
bgmm_comparison["Algorithm"] = "BGMM"
bgmm_comparison["Configuration"] = (
    bgmm_comparison["Maximum Components"]
)

comparison_df = pd.concat([
    gmm_comparison[
        ["Algorithm", "Configuration", "Clusters",
         "Silhouette", "ARI", "NMI"]
    ],
    bgmm_comparison[
        ["Algorithm", "Configuration", "Clusters",
         "Silhouette", "ARI", "NMI"]
    ]
], ignore_index=True)

print("GMM vs BGMM:")
display(comparison_df.round(4))


# Select GMM configuration with highest ARI
best_gmm_row = gmm_results_df.loc[gmm_results_df["ARI"].idxmax()]
best_gmm_n = int(best_gmm_row["Requested Components"])

best_gmm, gmm_labels = gmm_models[best_gmm_n]

# Select BGMM configuration with highest ARI
best_bgmm_row = bgmm_results_df.loc[bgmm_results_df["ARI"].idxmax()]
best_bgmm_n = int(best_bgmm_row["Maximum Components"])

best_bgmm, bgmm_labels = bgmm_models[best_bgmm_n]

print("Best GMM configuration:", best_gmm_n)
print("GMM metrics:")
print(evaluate_clustering(X_train_pca, y_train, gmm_labels))

print("\nBest BGMM configuration:", best_bgmm_n)
print("BGMM metrics:")
print(evaluate_clustering(X_train_pca, y_train, bgmm_labels))


display_cluster_faces(
    X_train_images,
    y_train,
    gmm_labels,
    f"GMM ({best_gmm_n} Components)",
    max_faces=12
)

display_cluster_faces(
    X_train_images,
    y_train,
    bgmm_labels,
    f"BGMM (Maximum {best_bgmm_n} Components)",
    max_faces=12
)


bgmm_priors = [0.1, 1.0, 10.0, 100.0]
bgmm_tuning_results = []
bgmm_tuned_models = {}

for prior in bgmm_priors:
    bgmm = BayesianGaussianMixture(
        n_components=40,
        covariance_type="diag",
        weight_concentration_prior_type="dirichlet_process",
        weight_concentration_prior=prior,
        max_iter=1000,
        n_init=3,
        init_params="kmeans",
        reg_covar=1e-5,
        random_state=42
    )

    bgmm.fit(X_train_pca)
    labels = bgmm.predict(X_train_pca)
    metrics = evaluate_clustering(
        X_train_pca,
        y_train,
        labels
    )

    metrics["Concentration Prior"] = prior
    metrics["Active Components"] = np.sum(bgmm.weights_ > 0.01)
    metrics["Converged"] = bgmm.converged_
    metrics["Iterations"] = bgmm.n_iter_
    bgmm_tuning_results.append(metrics)
    bgmm_tuned_models[prior] = (bgmm, labels)

bgmm_tuning_df = pd.DataFrame(bgmm_tuning_results)
bgmm_tuning_df = bgmm_tuning_df[
    ["Concentration Prior", "Clusters", "Active Components",
     "Silhouette", "ARI", "NMI", "Converged", "Iterations"]
]

print("BGMM Concentration Prior Tuning:")
display(bgmm_tuning_df.round(4))


for prior, (model, labels) in bgmm_tuned_models.items():

    print(f"\nConcentration Prior: {prior}")
    print("Converged:", model.converged_)
    print("Number of assigned clusters:", len(np.unique(labels)))
    print("Largest component weights:",
          np.round(np.sort(model.weights_)[::-1][:10], 4))


import os
os.environ["OMP_NUM_THREADS"] = "2"
bgmm_init_results = []
bgmm_init_models = {}

for init_method in ["kmeans", "random", "random_from_data"]:

    bgmm = BayesianGaussianMixture(
        n_components=40,
        covariance_type="diag",
        weight_concentration_prior_type="dirichlet_process",
        weight_concentration_prior=10.0,
        max_iter=1000,
        n_init=5,
        init_params=init_method,
        reg_covar=1e-4,
        random_state=42
    )

    bgmm.fit(X_train_pca)

    labels = bgmm.predict(X_train_pca)

    metrics = evaluate_clustering(
        X_train_pca,
        y_train,
        labels
    )

    metrics["Initialization"] = init_method
    metrics["Active Components"] = np.sum(bgmm.weights_ > 0.01)
    metrics["Converged"] = bgmm.converged_
    metrics["Iterations"] = bgmm.n_iter_

    bgmm_init_results.append(metrics)
    bgmm_init_models[init_method] = (bgmm, labels)

bgmm_init_df = pd.DataFrame(bgmm_init_results)

bgmm_init_df = bgmm_init_df[
    ["Initialization", "Clusters", "Active Components",
     "Silhouette", "ARI", "NMI", "Converged", "Iterations"]
]

display(bgmm_init_df.round(4))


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


def calculate_cluster_purity(true_labels, predicted_labels):
    true_labels = np.asarray(true_labels)
    predicted_labels = np.asarray(predicted_labels)

    # Exclude DBSCAN noise from the primary purity calculation
    assigned_mask = predicted_labels != -1

    assigned_true = true_labels[assigned_mask]
    assigned_pred = predicted_labels[assigned_mask]

    if len(assigned_pred) == 0:
        return np.nan, 0, 0, np.nan

    composition = pd.crosstab(
        assigned_pred,
        assigned_true
    )

    dominant_counts = composition.max(axis=1)
    correct_assignments = dominant_counts.sum()
    assigned_count = len(assigned_pred)
    purity = correct_assignments / assigned_count
    coverage = assigned_count / len(true_labels)

    # Alternative: count DBSCAN noise as one additional cluster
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
    return purity, assigned_count, len(composition), coverage, all_sample_purity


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
display(final_comparison_df.round(4))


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

    display(composition)

    # Save individual composition tables
    filename = (
        "cluster_composition_"
        + method.lower().replace(" ", "_")
        + ".csv"
    )

    composition.to_csv(filename)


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
    display(purity_table.round(4))


X_train_images = X_train.reshape(-1, 112, 92)

def display_cluster_faces(
    X_images,
    true_labels,
    cluster_labels,
    method_name,
    max_faces=12
):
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


display_cluster_faces(
    X_train_images, y_train,
    kmeans_labels, "K-Means"
)


display_cluster_faces(
    X_train_images, y_train,
    dbscan_labels, "DBSCAN"
)


display_cluster_faces(
    X_train_images, y_train,
    ward_labels, "Ward Hierarchical"
)


display_cluster_faces(
    X_train_images, y_train,
    gmm_labels, "GMM"
)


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

plt.suptitle("Clustering Algorithm Performance Comparison")
plt.tight_layout()
plt.show()


final_comparison_df.to_csv(
    "clustering_algorithm_comparison.csv",
    index=False
)

for method, table in cluster_composition_tables.items():
    filename = (
        "composition_"
        + method.lower().replace(" ", "_")
        + ".csv"
    )
    table.to_csv(filename)

for method, table in cluster_purity_tables.items():
    filename = (
        "purity_"
        + method.lower().replace(" ", "_")
        + ".csv"
    )
    table.to_csv(filename)

print("All clustering comparison tables exported successfully.")


# ## Cluster Evaluations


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


import numpy as np
import pandas as pd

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
    display(composition)

    print("\nCluster Composition (Percentages):")
    display(composition_percentages)

    print("\nCluster-Level Purity:")
    display(purity_table)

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

display(test_purity_comparison)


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


