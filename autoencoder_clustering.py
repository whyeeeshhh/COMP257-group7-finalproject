"""
COMP 257 - Group 7 - Final Project
Autoencoder vs PCA, then Autoencoder + K-Means and Autoencoder + DBSCAN

Script version of AE_KM_DB.ipynb.
"""

# # AE_KM_DB - Autoencoder + K-Means and Autoencoder + DBSCAN on UMIST faces
# 
# **What this notebook does**
# 1. **Data exploration and preprocessing** - the same steps as `COMP257_Group_7_FinalProject.ipynb` (load, duplicates, outliers, split, quick PCA), with small fixes.
# 2. **Dimensionality reduction** - a convolutional autoencoder compared with PCA using the same number of dimensions (32).
# 3. **Autoencoder + K-Means**
# 4. **Autoencoder + DBSCAN** - baseline, why it struggles, improvements, face examples and a lighting fix.
# 5. **Conclusions**
# 
# **How results are measured.** Clustering never sees the labels. We only use them afterwards to score how well the clusters match the 20 people:
# - **ARI** (Adjusted Rand Index): 1 = clusters match the people perfectly, 0 = no better than random.
# - **NMI** (Normalized Mutual Information): 0 to 1, also higher is better, but it looks better than ARI when there are many small clusters.
# - **Silhouette**: how well separated clusters are (-1 to 1). It does **not** use labels, so it can disagree with ARI.
# 
# Settings are chosen on the **validation** set and reported on the **test** set, so the test numbers are honest.
# 
# **Requirements:** `umist_cropped.mat` in the same folder as this notebook, and `pip install tensorflow`. A full run takes about 10-15 minutes on CPU (two autoencoders are trained).

# ## 0. Setup


import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["OMP_NUM_THREADS"] = "2"     # avoids the KMeans memory-leak warning on Windows

import hashlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.io import loadmat
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import pdist, cdist, squareform
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.cluster import KMeans, DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (silhouette_score, adjusted_rand_score,
                             normalized_mutual_info_score)
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

tf.get_logger().setLevel("ERROR")
pd.set_option('display.width', 200)
pd.set_option('display.max_columns', 30)

SEED = 42
H, W = 112, 92
LATENT = 32          # size of the reduced space for both PCA and the autoencoder
np.random.seed(SEED)


# ## 1. Data exploration and preprocessing
# 
# Same steps and notes as `COMP257_Group_7_FinalProject.ipynb`. The dataset is the cropped version of UMIST: 20 people, faces at different poses going from side profile to frontal.
# 
# Changes from the original notebook:
# - all imports are in the setup cell above (no repeated imports)
# - the PCA variance plot marks 10 / 20 / 50 / 100 components, as the assignment asks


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

# ## quick PCA
# 
# fitting only on train (dont want to leak val/test into it). mostly to see how compressible the images are + the classic eigenfaces plot.


pca = PCA().fit(X_train)
cum_var = np.cumsum(pca.explained_variance_ratio_)

for t in [0.8, 0.9, 0.95]:
    print(f'{int(t*100)}% variance -> {np.argmax(cum_var >= t) + 1} components')
for n in [10, 20, 50, 100]:
    print(f'{n} components -> {cum_var[n - 1]:.1%} variance')

plt.figure(figsize=(8, 4))
plt.plot(np.arange(1, len(cum_var) + 1), cum_var)
for n in [10, 20, 50, 100]:
    plt.scatter(n, cum_var[n - 1], zorder=3)
    plt.annotate(f'{n}: {cum_var[n - 1]:.0%}', (n, cum_var[n - 1]),
                 textcoords='offset points', xytext=(6, -12))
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

# ## 2. Dimensionality reduction: PCA vs Autoencoder
# 
# Both methods compress each face from **10,304 pixels to 32 numbers**, so they can be compared fairly.
# 
# - **PCA** finds the 32 straight-line (linear) combinations of pixels that keep the most variance.
# - **Autoencoder** is a neural network with two halves:
#   - the **encoder** squeezes the image down to 32 numbers (the *latent code*)
#   - the **decoder** rebuilds the full image from those 32 numbers
# 
#   It is trained to make the rebuilt image match the original, **without labels**. To succeed it has to store what matters most in the 32 numbers. Convolution layers look at local pixel patterns (edges, eyes, hair), and non-linear activations let it learn curved patterns PCA cannot.
# 
# After training we only keep the encoder: its 32 numbers are the input for clustering.

# ### 2.1 PCA with 32 components


pca32 = PCA(n_components=LATENT, random_state=SEED).fit(X_train)
P_train, P_val, P_test = pca32.transform(X_train), pca32.transform(X_val), pca32.transform(X_test)
R_pca = pca32.inverse_transform(P_test)
pca_test_mse = np.mean((R_pca - X_test) ** 2)
print(f'PCA {LATENT}: {cum_var[LATENT - 1]:.1%} variance, test reconstruction MSE = {pca_test_mse:.5f}')


# ### 2.2 Autoencoder
# 
# Architecture:
# - **Encoder:** 3 convolution layers, each halving the image size (112x96 -> 56x48 -> 28x24 -> 14x12), then a dense layer with 32 outputs.
# - **Decoder:** the mirror image, ending with a sigmoid so pixels are between 0 and 1.
# - The images are padded from 92 to 96 pixels wide so the width halves cleanly 3 times, and cropped back at the end.
# 
# Training: on the **train set only**, with the validation set used for early stopping (stop when validation loss has not improved for 25 epochs, then keep the best weights).


def build_autoencoder(latent_dim):
    inp = keras.Input(shape=(H, W, 1))
    x = layers.ZeroPadding2D(((0, 0), (2, 2)))(inp)                              # 112x96
    x = layers.Conv2D(32, 3, strides=2, padding="same", activation="relu")(x)    # 56x48
    x = layers.Conv2D(64, 3, strides=2, padding="same", activation="relu")(x)    # 28x24
    x = layers.Conv2D(128, 3, strides=2, padding="same", activation="relu")(x)   # 14x12
    x = layers.Flatten()(x)
    z = layers.Dense(latent_dim, name="latent")(x)

    x = layers.Dense(14 * 12 * 128, activation="relu")(z)
    x = layers.Reshape((14, 12, 128))(x)
    x = layers.Conv2DTranspose(64, 3, strides=2, padding="same", activation="relu")(x)
    x = layers.Conv2DTranspose(32, 3, strides=2, padding="same", activation="relu")(x)
    x = layers.Conv2DTranspose(1, 3, strides=2, padding="same", activation="sigmoid")(x)
    out = layers.Cropping2D(((0, 0), (2, 2)))(x)                                  # 112x92

    ae = keras.Model(inp, out)
    encoder = keras.Model(inp, z)
    ae.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
    return ae, encoder


def to_img(A):
    return A.reshape(-1, H, W, 1)


keras.utils.set_random_seed(SEED)
autoencoder, encoder = build_autoencoder(LATENT)
history = autoencoder.fit(
    to_img(X_train), to_img(X_train),
    validation_data=(to_img(X_val), to_img(X_val)),
    epochs=300, batch_size=32, shuffle=True, verbose=0,
    callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=25,
                                             restore_best_weights=True)])
print("epochs trained:", len(history.history["loss"]))

plt.figure(figsize=(8, 4))
plt.plot(history.history["loss"], label="train")
plt.plot(history.history["val_loss"], label="validation")
plt.yscale("log")
plt.xlabel("epoch")
plt.ylabel("MSE")
plt.title("Autoencoder training")
plt.legend()
plt.grid(alpha=0.3)
plt.show()


# ### 2.3 Reconstruction: PCA vs Autoencoder (test images)


R_ae = autoencoder.predict(to_img(X_test), verbose=0).reshape(len(X_test), -1)
ae_test_mse = np.mean((R_ae - X_test) ** 2)
pca95 = PCA(n_components=0.95, random_state=SEED).fit(X_train)
pca95_mse = np.mean((pca95.inverse_transform(pca95.transform(X_test)) - X_test) ** 2)

print(f"test reconstruction MSE  Autoencoder {LATENT}: {ae_test_mse:.5f}")
print(f"                         PCA {LATENT}:         {pca_test_mse:.5f}")
print(f"                         PCA {pca95.n_components_} (95%):   {pca95_mse:.5f}")

idx = np.linspace(0, len(X_test) - 1, 8).astype(int)
fig, axes = plt.subplots(3, 8, figsize=(14, 6))
for r, (name, imgs) in enumerate([("original", X_test), (f"PCA {LATENT}", R_pca),
                                  (f"Autoencoder {LATENT}", R_ae)]):
    for c, i in enumerate(idx):
        axes[r, c].imshow(imgs[i].reshape(H, W), cmap="gray", vmin=0, vmax=1)
        axes[r, c].axis("off")
    axes[r, 0].set_title(name, loc="left")
plt.suptitle("Test images rebuilt from 32 numbers")
plt.tight_layout()
plt.show()


# ### 2.4 How the two spaces look
# 
# The latent codes are standardised (scaler fit on train only). For plotting, each 32-D space is projected onto its first 2 principal components and coloured by person.


scaler = StandardScaler().fit(encoder.predict(to_img(X_train), verbose=0))
Z_train = scaler.transform(encoder.predict(to_img(X_train), verbose=0))
Z_val = scaler.transform(encoder.predict(to_img(X_val), verbose=0))
Z_test = scaler.transform(encoder.predict(to_img(X_test), verbose=0))

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
for ax, E, name in [(axes[0], P_train, "PCA space"), (axes[1], Z_train, "Autoencoder space")]:
    E2 = PCA(n_components=2, random_state=SEED).fit_transform(E)
    sc = ax.scatter(E2[:, 0], E2[:, 1], c=y_train, cmap="tab20", s=18)
    ax.set_title(f"{name} (train), coloured by person")
    ax.set_xlabel("component 1")
    ax.set_ylabel("component 2")
plt.colorbar(sc, ax=axes, label="person idx")
plt.show()


# **Observations - dimensionality reduction**
# - With the same 32 numbers, the autoencoder rebuilds test faces with **~35% less error** than PCA (MSE 0.0031 vs 0.0048). That is close to PCA with all 95 components (0.0026).
# - PCA 32 keeps 85.9% of the variance. Its rebuilds are blurry and "ghosted" (two poses blended); the autoencoder keeps hair, glasses and face shape.
# - Early stopping ended at 121 epochs. Validation loss levels off around epoch 40 while training loss keeps dropping (some over-fitting with only 395 images); `restore_best_weights` keeps the best epoch.
# - In the PCA plot each person forms a curved trail - the head turning from profile to frontal. The first components follow **pose more than identity**, which is the main challenge for clustering.

# ## 3. Autoencoder + K-Means
# 
# K-Means splits the data into **k** groups by placing k centres and assigning every image to its nearest centre. It needs k in advance and prefers round, similar-sized groups.
# 
# New images (val / test) are assigned with `predict()` - the nearest centre.


def scores(E, labels, y_true):
    mask = labels != -1
    n_clusters = len(set(labels[mask]))
    sil = silhouette_score(E[mask], labels[mask]) if n_clusters >= 2 else np.nan
    return {"clusters": n_clusters,
            "noise %": round(100 * (1 - mask.mean()), 1),
            "silhouette": round(sil, 3),
            "ARI": round(adjusted_rand_score(y_true, labels), 3),
            "NMI": round(normalized_mutual_info_score(y_true, labels), 3)}


# ### 3.1 Choosing k
# 
# There are 20 people, so k = 20 is the natural choice. The silhouette curve shows what the data itself prefers. We go up to k = 40 so we can see what happens past 20.


k_values = range(2, 121)
sil_k = [silhouette_score(Z_train, KMeans(k, n_init=10, random_state=SEED).fit_predict(Z_train))
         for k in k_values]
best_k = list(k_values)[int(np.argmax(sil_k))]
print(f"best silhouette at k = {best_k}, silhouette at k = 20: {sil_k[20 - 2]:.3f}")

plt.figure(figsize=(9, 4))
plt.plot(k_values, sil_k, marker="o", ms=3)
plt.axvline(20, color="gray", ls="--", label="20 people")
plt.xlabel("k")
plt.ylabel("silhouette (train)")
plt.title("K-Means on autoencoder codes: silhouette vs k")
plt.legend()
plt.grid(alpha=0.3)
plt.show()


# ### 3.2 K-Means with k = 20


kmeans = KMeans(n_clusters=70, n_init=10, random_state=SEED).fit(Z_train)
km_train, km_val, km_test = kmeans.labels_, kmeans.predict(Z_val), kmeans.predict(Z_test)

km_results = pd.DataFrame([{"split": s, **scores(E, lab, yt)} for s, E, lab, yt in [
    ("train", Z_train, km_train, y_train),
    ("val", Z_val, km_val, y_val),
    ("test", Z_test, km_test, y_test)]])
print(km_results.to_string(index=False))


# ### 3.3 Which people end up in which cluster


ct = pd.crosstab(pd.Series(y_train, name="Actual Identity"), pd.Series(km_train, name="K-Means Cluster"))
purity = ct.max(axis=0) / ct.sum(axis=0)
print(f"mean cluster purity: {purity.mean():.2f}")
print(f"clusters with a single person: {((ct > 0).sum(axis=0) == 1).sum()} / 20")
print(f"people split over 2+ clusters: {((ct > 0).sum(axis=1) >= 2).sum()} / 20")

plt.figure(figsize=(12, 7))
plt.imshow(ct.values, aspect="auto", cmap="Blues")
plt.colorbar(label="number of images")
plt.yticks(range(20), person_ids)
plt.xticks(range(ct.shape[1]), ct.columns)
plt.xlabel("K-Means cluster")
plt.ylabel("actual identity")
plt.title("Autoencoder + K-Means: person vs cluster (train)")
plt.show()


# ### 3.4 What K-Means groups together
# 
# The least pure clusters show what K-Means is really grouping by. Each tile is titled with the true person.


faces_train = X_train.reshape(-1, H, W)
faces_test = X_test.reshape(-1, H, W)


def show_faces(groups, title, n=10):
    # groups: list of (row label, image indices); each tile is titled with the true person
    fig, axes = plt.subplots(len(groups), n, figsize=(1.45 * n, 1.9 * len(groups)), squeeze=False)
    for r, (label, idx) in enumerate(groups):
        pick = idx[np.linspace(0, len(idx) - 1, min(n, len(idx))).astype(int)] if len(idx) else []
        for c in range(n):
            axes[r, c].axis("off")
            if c < len(pick):
                axes[r, c].imshow(faces_train[pick[c]], cmap="gray")
                axes[r, c].set_title(person_ids[y_train[pick[c]]], fontsize=8)
        axes[r, 0].text(-0.15, 0.5, label, transform=axes[r, 0].transAxes,
                        ha="right", va="center", fontsize=9)
    plt.suptitle(title)
    plt.tight_layout(rect=(0.06, 0, 1, 1))
    plt.show()


def describe(lab, k):
    idx = np.where(lab == k)[0]
    people = pd.Series(y_train[idx]).value_counts()
    return f"cluster {k}\n{len(idx)} imgs, {len(people)} people\npurity {people.iloc[0] / len(idx):.0%}", idx


worst = purity.sort_values().index[:3]
show_faces([describe(km_train, k) for k in worst], "K-Means: the 3 least pure clusters")


# ### 3.5 Small changes we tried for K-Means
# 
# - **Cosine distance:** scale each code to length 1, so only its direction counts (removes overall intensity).
# - **More clusters (k = 30, 40):** lets K-Means split each person by pose without having to merge people.


C_train, C_val, C_test = normalize(Z_train), normalize(Z_val), normalize(Z_test)
rows = []
for name, Etr, Ete, k in [("euclidean, k=20", Z_train, Z_test, 20),
                          ("cosine, k=20", C_train, C_test, 20),
                          ("cosine, k=30", C_train, C_test, 30),
                          ("cosine, k=40", C_train, C_test, 40)]:
    m = KMeans(k, n_init=20, random_state=SEED).fit(Etr)
    rows.append({"K-Means": name,
                 "train ARI": round(adjusted_rand_score(y_train, m.labels_), 3),
                 "test ARI": round(adjusted_rand_score(y_test, m.predict(Ete)), 3)})
print(pd.DataFrame(rows).to_string(index=False))


# **Observations - Autoencoder + K-Means**
# - Test ARI is only **0.26** (train 0.33). NMI looks better (0.69) because NMI is generous with many small clusters - ARI is the more reliable number here.
# - K-Means groups by **pose, not person**: the least pure clusters are, for example, frontal faces of several different people. Every one of the 20 people is split across 2+ clusters and mean cluster purity is only 0.59.
# - Silhouette keeps rising past k = 20 and peaks at **k = 39**: the data prefers about 2 groups per person (roughly profile vs frontal). Silhouette measures separation, not whether clusters match people, so we keep k = 20.
# - Small changes do not fix it: cosine distance gives 0.29, and k = 30 gives the best K-Means result at 0.35 (it can split each person by pose instead of merging people).
# - K-Means is also unstable here: the same k = 20 gives test ARI 0.26 with `n_init=10` and 0.31 with `n_init=20`.
# - The reason: K-Means makes round clusters, but each person is a long curved chain of head positions.

# ## 4. Autoencoder + DBSCAN
# 
# DBSCAN groups points that are packed closely together:
# - **eps** - how close two images must be to count as neighbours
# - **min_samples** - how many neighbours a point needs to be a *core* point
# - points that are not close to any core point are marked **noise** (label -1)
# 
# It does not need k, and it can follow long, curved shapes - like a person's chain of images as the head turns.
# 
# DBSCAN has no `predict()`. For val / test images we give each one the cluster of its nearest **core** training point if that point is within eps, otherwise it is noise.


def ari(y_true, labels):
    return adjusted_rand_score(y_true, labels)


def dbscan_predict(model, E_train, E_new):
    core = model.core_sample_indices_
    dist, nn = NearestNeighbors(n_neighbors=1).fit(E_train[core]).kneighbors(E_new)
    labels = model.labels_[core][nn[:, 0]]
    labels[dist[:, 0] > model.eps] = -1
    return labels


def summary(name, y_true, labels):
    return {"model": name,
            "clusters": len(set(labels) - {-1}),
            "noise %": round(100 * np.mean(labels == -1), 1),
            "ARI": round(ari(y_true, labels), 3),
            "NMI": round(normalized_mutual_info_score(y_true, labels), 3)}


def eps_grid(E, n=60):
    # eps values covering the useful range of the k-distance curve
    d2 = NearestNeighbors(n_neighbors=2).fit(E).kneighbors(E)[0][:, -1]
    d6 = NearestNeighbors(n_neighbors=6).fit(E).kneighbors(E)[0][:, -1]
    return np.linspace(np.percentile(d2, 5), np.percentile(d6, 99), n)


# ### 4.1 Baseline
# 
# The standard approach, as in the original notebook: euclidean distance, a k-distance plot to find the eps range, then a grid over eps and min_samples (3, 5, 8, 10), keeping the setting with the best **train** ARI.


fig, ax = plt.subplots(figsize=(9, 4.5))
for ms in [3, 5, 8, 10]:
    d = NearestNeighbors(n_neighbors=ms).fit(Z_train).kneighbors(Z_train)[0][:, -1]
    ax.plot(np.sort(d), label=f"min_samples = {ms}")
ax.set_xlabel("points (sorted)")
ax.set_ylabel("distance to k-th neighbour")
ax.set_title("k-distance plot (autoencoder codes)")
ax.legend()
ax.grid(alpha=0.3)
plt.show()

rows = []
for ms in [3, 5, 8, 10]:
    for eps in eps_grid(Z_train):
        lab = DBSCAN(eps=eps, min_samples=ms).fit_predict(Z_train)
        rows.append({"eps": eps, "min_samples": ms, "train ARI": ari(y_train, lab)})
best = pd.DataFrame(rows).sort_values("train ARI", ascending=False).iloc[0]

base = DBSCAN(eps=best["eps"], min_samples=int(best["min_samples"])).fit(Z_train)
base_test = dbscan_predict(base, Z_train, Z_test)
print(f"baseline: eps = {base.eps:.2f}, min_samples = {base.min_samples}")
print(pd.DataFrame([summary("baseline - train", y_train, base.labels_),
                    summary("baseline - test", y_test, base_test)]).to_string(index=False))


# ### 4.2 Why DBSCAN struggles
# 
# Three checks:
# 1. **Is the latent space good?** For each image, is its nearest neighbour the same person?
# 2. **Can one eps work for everyone?** For each person:
#    - *connect* = the biggest gap inside their own chain of images (eps must be **above** this to keep them in one cluster)
#    - *merge* = the distance to the closest other person (eps must be **below** this to keep them separate)
# 3. **Do people have different densities?**


D = squareform(pdist(Z_train))
np.fill_diagonal(D, np.inf)
print(f"nearest neighbour is the same person: {np.mean(y_train[D.argmin(1)] == y_train):.1%}")

gaps = []
for p in range(20):
    Pp = Z_train[y_train == p]
    gaps.append({"person": person_ids[p],
                 "connect": minimum_spanning_tree(squareform(pdist(Pp))).toarray().max(),
                 "merge": cdist(Pp, Z_train[y_train != p]).min()})
gaps = pd.DataFrame(gaps)
grid = np.linspace(gaps[["connect", "merge"]].values.min(), gaps[["connect", "merge"]].values.max(), 500)
best_single = max(((gaps["connect"] < e) & (gaps["merge"] > e)).sum() for e in grid)
print(f"people with connect < merge: {(gaps['connect'] < gaps['merge']).sum()} / 20")
print(f"best single eps keeps {best_single} / 20 people whole AND separate")

kd = NearestNeighbors(n_neighbors=3).fit(Z_train).kneighbors(Z_train)[0][:, -1]
dens = pd.Series(kd).groupby(y_train).median()
print(f"tightest person is {dens.max() / dens.min():.1f}x denser than the loosest")

plt.figure(figsize=(11, 4.5))
xpos = np.arange(20)
plt.bar(xpos - 0.2, gaps["connect"], width=0.4, label="biggest gap inside the person (connect)")
plt.bar(xpos + 0.2, gaps["merge"], width=0.4, label="distance to nearest other person (merge)")
plt.axhline(base.eps, color="black", ls="--", label=f"baseline eps = {base.eps:.2f}")
plt.xticks(xpos, gaps["person"])
plt.ylabel("distance in latent space")
plt.title("One eps cannot keep every person whole and separate")
plt.legend()
plt.tight_layout()
plt.show()


# **Observations - why DBSCAN struggles**
# - Baseline: eps = 3.60, min_samples = 3 gives test ARI **0.50**, 23 clusters and 8% noise on test. Already much better than K-Means.
# - The latent space is good locally: **97.7%** of images have the same person as their nearest neighbour.
# - But for most people (16 / 20), the biggest gap inside their own pose chain is **larger** than the distance to another person. No single eps fits: the best one keeps only **4 / 20** people whole and separate.
# - The gaps are pose gaps (profile vs frontal), and the split makes them bigger: the train set has only 70% of each person's frames.
# - Density also differs 2.6x between people, so one eps is too strict for some people and too loose for others.

# ### 4.3 Improvement 1: cosine distance + min_samples = 2
# 
# - **Cosine distance:** compare the *direction* of the codes, not their length. Length tends to carry brightness and contrast, which is not identity.
# - **min_samples = 2:** DBSCAN then simply follows nearest-neighbour links, which are almost always the same person. It also suits people with few images.
# - eps is chosen on the **validation** set (not train), and the test set is only used for the final score.


rows = []
for ms in [2, 3, 4, 5]:
    for eps in eps_grid(C_train):
        m = DBSCAN(eps=eps, min_samples=ms).fit(C_train)
        if len(m.core_sample_indices_) == 0:
            continue
        rows.append({"eps": eps, "min_samples": ms,
                     "clusters": len(set(m.labels_) - {-1}),
                     "train ARI": ari(y_train, m.labels_),
                     "val ARI": ari(y_val, dbscan_predict(m, C_train, C_val)),
                     "test ARI": ari(y_test, dbscan_predict(m, C_train, C_test))})
tune = pd.DataFrame(rows)
best = tune.sort_values("val ARI", ascending=False).iloc[0]
print(tune.sort_values("val ARI", ascending=False).head(5).round(3).to_string(index=False))

improved = DBSCAN(eps=best["eps"], min_samples=int(best["min_samples"])).fit(C_train)
imp_test = dbscan_predict(improved, C_train, C_test)
print(f"\nchosen on val: eps = {improved.eps:.3f}, min_samples = {improved.min_samples}")
print(pd.DataFrame([summary("improved - train", y_train, improved.labels_),
                    summary("improved - test", y_test, imp_test)]).to_string(index=False))

t2 = tune[tune["min_samples"] == int(best["min_samples"])]
plt.figure(figsize=(10, 4.5))
for col in ["train ARI", "val ARI", "test ARI"]:
    plt.plot(t2["eps"], t2[col], marker="o", ms=3, label=col)
plt.axvline(improved.eps, color="gray", ls="--", label="chosen eps")
plt.xlabel("eps (cosine space)")
plt.ylabel("ARI")
plt.title(f"Cosine DBSCAN, min_samples = {improved.min_samples}: ARI vs eps")
plt.legend()
plt.grid(alpha=0.3)
plt.show()


# ### 4.4 Improvement 2: cluster all 565 images
# 
# Clustering does not learn from labels, so it is normal to cluster the whole dataset. More frames per person fill the gaps in each pose chain. Labels are still only used to choose eps (val part) and to score (test part).


C_all = np.vstack([C_train, C_val, C_test])
y_all = np.concatenate([y_train, y_val, y_test])
n_tr, n_va = len(C_train), len(C_val)
val_idx = np.arange(n_tr, n_tr + n_va)
test_idx = np.arange(n_tr + n_va, len(C_all))

rows = []
for ms in [2, 3, 4, 5]:
    for eps in eps_grid(C_all):
        lab = DBSCAN(eps=eps, min_samples=ms).fit_predict(C_all)
        rows.append({"eps": eps, "min_samples": ms, "val ARI": ari(y_all[val_idx], lab[val_idx])})
best = pd.DataFrame(rows).sort_values("val ARI", ascending=False).iloc[0]

all_lab = DBSCAN(eps=best["eps"], min_samples=int(best["min_samples"])).fit_predict(C_all)
print(f"chosen on val: eps = {best['eps']:.3f}, min_samples = {int(best['min_samples'])}")
print(pd.DataFrame([summary("all images - test part", y_all[test_idx], all_lab[test_idx]),
                    summary("all images - everything", y_all, all_lab)]).to_string(index=False))


# ### 4.5 Where the errors are
# 
# - **merge** - different people in one cluster (wrongly grouped images)
# - **noise** - images left out
# - **split** - one person spread over several clusters (pieces per person)


for name, lab in [("baseline", base.labels_), ("improved", improved.labels_)]:
    ct_ = pd.crosstab(lab, y_train).drop(index=-1, errors="ignore")
    size = ct_.sum(axis=1)
    big = size.idxmax()
    print(f"{name}: largest cluster {size[big]} images from {(ct_.loc[big] > 0).sum()} people | "
          f"wrongly grouped images {int((size - ct_.max(axis=1)).sum())} | "
          f"noise {np.sum(lab == -1)} | pieces per person {(ct_ > 0).sum(axis=0).mean():.2f}")


# **Observations - improvements**
# - Cosine + min_samples = 2, tuned on validation: test ARI **0.50 -> 0.74**, test noise 8% -> 3.5%. Train, val and test move together (0.78 / 0.76 / 0.74), so this is not just over-fitting the validation set.
# - The good range is eps 0.62-0.68. Above ~0.70 people start merging and ARI collapses - DBSCAN has a sharp cliff.
# - Clustering all 565 images: test ARI **0.81**, because more frames fill the pose gaps.
# - What changed: the baseline had one 63-image cluster mixing 5 people. The improved model breaks it up - wrongly grouped images 65 -> 34, noise 31 -> 9. Splits actually increase slightly (1.65 -> 2.10 pieces per person), but merging people costs ARI far more than splitting one.

# ### 4.6 Face examples: what the clusters contain
# 
# All tiles are titled with the **true** person.


lab = improved.labels_
ct_i = pd.crosstab(lab, y_train).drop(index=-1, errors="ignore")
size_i = ct_i.sum(axis=1)
purity_i = ct_i.max(axis=1) / size_i

good = size_i[purity_i[purity_i == 1].index].sort_values(ascending=False).index[:4]
show_faces([describe(lab, k) for k in good], "Biggest pure clusters - one person across many poses")

mixed = size_i[purity_i < 1].sort_values(ascending=False).index
show_faces([describe(lab, k) for k in mixed], "Clusters that mix people")


pieces = (ct_i > 0).sum(axis=0).sort_values(ascending=False)
rows = []
for p in pieces.index[:2]:
    for k in ct_i.index[ct_i[p] > 0]:
        idx = np.where((lab == k) & (y_train == p))[0]
        rows.append((f"{person_ids[p]} - cluster {k}\n{len(idx)} imgs", idx))
show_faces(rows, "The same person split into several clusters")

show_faces([(f"noise\n{np.sum(lab == -1)} imgs", np.where(lab == -1)[0])], "Noise points")


b_ct = pd.crosstab(base.labels_, y_train).drop(index=-1, errors="ignore")
b_big = b_ct.sum(axis=1).idxmax()
b_idx = np.where(base.labels_ == b_big)[0]
rows = [(f"baseline\ncluster {b_big}\n{len(b_idx)} imgs, {(b_ct.loc[b_big] > 0).sum()} people", b_idx)]
for k in pd.Series(lab[b_idx]).value_counts().index[:3]:
    idx = b_idx[lab[b_idx] == k]
    rows.append((("improved: noise" if k == -1 else f"improved\ncluster {k}") + f"\n{len(idx)} imgs", idx))
show_faces(rows, "Baseline's biggest cluster, and where the improved model put those images")


rng = np.random.RandomState(SEED)
sample = rng.choice(len(X_test), 6, replace=False)
fig, axes = plt.subplots(len(sample), 7, figsize=(10, 1.9 * len(sample)))
for r, t in enumerate(sample):
    k = imp_test[t]
    axes[r, 0].imshow(faces_test[t], cmap="gray")
    axes[r, 0].set_title(f"TEST: {person_ids[y_test[t]]}", fontsize=8, color="blue")
    if k == -1:
        verdict, members = "noise", []
    else:
        members = np.where(lab == k)[0]
        major = pd.Series(y_train[members]).mode()[0]
        verdict = f"cluster {k}: " + ("correct" if major == y_test[t] else "wrong")
        members = members[np.linspace(0, len(members) - 1, min(6, len(members))).astype(int)]
    for c in range(7):
        axes[r, c].axis("off")
    for c, i in enumerate(members, start=1):
        axes[r, c].imshow(faces_train[i], cmap="gray")
        axes[r, c].set_title(person_ids[y_train[i]], fontsize=8)
    axes[r, 1].text(-0.1, 1.25, verdict, transform=axes[r, 1].transAxes, fontsize=9,
                    color="green" if "correct" in verdict else "red")
plt.suptitle("Test images (left) and train images of the cluster they were assigned to")
plt.tight_layout()
plt.show()

correct = [pd.Series(y_train[lab == k]).mode()[0] == y_test[t] for t, k in enumerate(imp_test) if k != -1]
print(f"test images put in a cluster whose majority is the right person: "
      f"{np.mean(correct):.1%} of {len(correct)} (noise: {np.sum(imp_test == -1)})")


# **Observations - face examples**
# - The biggest pure clusters (1s, 1a, 1l, 1r) each hold one person from side profile to frontal: DBSCAN follows the chain of gradually turning faces.
# - Mixed clusters are look-alikes: 1h + 1i (two women, similar hair), 1n + 1p (similar men), 1b + 1c. The mistakes make sense.
# - Splits are pose splits: 1q ends up in 5 clusters and 1d in 4, each piece a different head angle.
# - Noise is mostly frontal faces - each person has few frontal frames, and frontal faces of different people sit close together.
# - **91.5%** of the 82 test images that got a cluster landed in one whose majority is the right person (3 were noise).

# ### 4.7 Lighting fix
# 
# The exploration showed lighting differs between people (1a is much brighter), and dividing by 255 does not remove that. A brighter photo raises almost every pixel, so the same person can look "far" from their own photos and "close" to other people under similar light.
# 
# We handle lighting at three stages:
# 1. **Before the autoencoder - histogram equalisation:** spread each image's grey levels evenly, so every image gets the same overall brightness and contrast.
# 2. **Inside the autoencoder - lighting augmentation:** during training, each input face is randomly made brighter/darker, higher/lower contrast and shifted a few pixels, but the target is the clean face. The model learns that lighting does not change who someone is. Augmentation is only used for training.
# 3. **After the autoencoder - cosine distance:** already used above.
# 
# Then we **check** that bright photos no longer end up as noise or in mixed clusters.

# #### Step 1: histogram equalisation


def equalize(img):
    # map each grey level to its cumulative share of pixels
    hist = np.bincount(img.ravel(), minlength=256)
    cdf = hist.cumsum().astype(np.float32)
    cdf = (cdf - cdf.min()) / (cdf.max() - cdf.min())
    return cdf[img]


X_eq = np.array([equalize(img) for img in X])
X_eq_flat = X_eq.reshape(len(X_eq), -1).astype(np.float32)
Xe_train, Xe_tmp, _, _ = train_test_split(X_eq_flat, y, test_size=0.3, stratify=y, random_state=SEED)
Xe_val, Xe_test, _, _ = train_test_split(Xe_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=SEED)

bright = X_flat.mean(axis=1)
print(f"image brightness before: {bright.min():.2f} to {bright.max():.2f} (std {bright.std():.3f})")
print(f"image brightness after:  {X_eq_flat.mean(1).min():.2f} to {X_eq_flat.mean(1).max():.2f} "
      f"(std {X_eq_flat.mean(1).std():.3f})")

order = np.argsort(bright)
show_idx = np.concatenate([order[-4:], order[:4]])
fig, axes = plt.subplots(2, 8, figsize=(14, 4.4))
for c, i in enumerate(show_idx):
    axes[0, c].imshow(X[i], cmap="gray", vmin=0, vmax=255)
    axes[0, c].set_title(f"{person_ids[y[i]]}  mean {bright[i]:.2f}", fontsize=8)
    axes[1, c].imshow(X_eq[i], cmap="gray", vmin=0, vmax=1)
    axes[1, c].set_title(f"equalised  mean {X_eq_flat[i].mean():.2f}", fontsize=8)
for ax in axes.flat:
    ax.axis("off")
plt.suptitle("4 brightest and 4 darkest images: original (top) vs histogram equalised (bottom)")
plt.tight_layout()
plt.show()


# #### Step 2: autoencoder trained on randomly re-lit faces


augment = keras.Sequential([
    layers.RandomBrightness(0.15, value_range=(0, 1), seed=SEED),
    layers.RandomContrast(0.3, seed=SEED),
    layers.RandomTranslation(4 / H, 4 / W, fill_mode="nearest", seed=SEED),
])

# input = augmented face, target = clean face
train_ds = (tf.data.Dataset.from_tensor_slices(to_img(Xe_train))
            .shuffle(len(Xe_train), seed=SEED)
            .batch(32)
            .map(lambda x: (tf.clip_by_value(augment(x, training=True), 0, 1), x)))

keras.utils.set_random_seed(SEED)
autoencoder_l, encoder_l = build_autoencoder(LATENT)
hist_l = autoencoder_l.fit(train_ds, validation_data=(to_img(Xe_val), to_img(Xe_val)),
                           epochs=300, verbose=0, shuffle=False,
                           callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=25,
                                                                    restore_best_weights=True)])
print("epochs trained:", len(hist_l.history["loss"]))

demo = augment(np.repeat(to_img(Xe_train[:1]), 6, axis=0), training=True).numpy().clip(0, 1)
fig, axes = plt.subplots(1, 7, figsize=(12, 2.4))
axes[0].imshow(Xe_train[0].reshape(H, W), cmap="gray", vmin=0, vmax=1)
axes[0].set_title("target (clean)", fontsize=8)
for c in range(6):
    axes[c + 1].imshow(demo[c, :, :, 0], cmap="gray", vmin=0, vmax=1)
    axes[c + 1].set_title(f"input {c + 1}", fontsize=8)
for ax in axes:
    ax.axis("off")
plt.suptitle("Training inputs are re-lit and shifted; the autoencoder must rebuild the clean face")
plt.tight_layout()
plt.show()

scaler_l = StandardScaler().fit(encoder_l.predict(to_img(Xe_train), verbose=0))
L_train, L_val, L_test = (normalize(scaler_l.transform(encoder_l.predict(to_img(A), verbose=0)))
                          for A in (Xe_train, Xe_val, Xe_test))      # step 3: cosine


# #### Step 3: cosine DBSCAN on the new codes (eps chosen on validation)


rows = []
for ms in [2, 3]:
    for eps in eps_grid(L_train, 80):
        m = DBSCAN(eps=eps, min_samples=ms).fit(L_train)
        if len(m.core_sample_indices_) == 0:
            continue
        rows.append({"eps": eps, "min_samples": ms,
                     "clusters": len(set(m.labels_) - {-1}),
                     "train ARI": ari(y_train, m.labels_),
                     "val ARI": ari(y_val, dbscan_predict(m, L_train, L_val)),
                     "test ARI": ari(y_test, dbscan_predict(m, L_train, L_test))})
tune_l = pd.DataFrame(rows)
best = tune_l.sort_values("val ARI", ascending=False).iloc[0]
print(tune_l.sort_values("val ARI", ascending=False).head(5).round(3).to_string(index=False))

lighting = DBSCAN(eps=best["eps"], min_samples=int(best["min_samples"])).fit(L_train)
light_test = dbscan_predict(lighting, L_train, L_test)
print(f"\nchosen on val: eps = {lighting.eps:.3f}, min_samples = {lighting.min_samples}")
print(pd.DataFrame([summary("lighting - train", y_train, lighting.labels_),
                    summary("lighting - test", y_test, light_test)]).to_string(index=False))

L_all = np.vstack([L_train, L_val, L_test])
rows = []
for eps in eps_grid(L_all, 80):
    lab_all = DBSCAN(eps=eps, min_samples=2).fit_predict(L_all)
    rows.append({"eps": eps, "val ARI": ari(y_all[val_idx], lab_all[val_idx])})
eps_all = pd.DataFrame(rows).sort_values("val ARI", ascending=False).iloc[0]["eps"]
light_all = DBSCAN(eps=eps_all, min_samples=2).fit_predict(L_all)
print(pd.DataFrame([summary("lighting, all images - test part", y_all[test_idx], light_all[test_idx]),
                    summary("lighting, all images - everything", y_all, light_all)]).to_string(index=False))


# #### Step 4: check that lighting no longer drives the clusters


bright_train = X_train.mean(axis=1)
top = bright_train >= np.percentile(bright_train, 90)          # brightest 10% of train images


def left_out_or_mixed(lab):
    c_ = pd.crosstab(lab, y_train)
    mixed_ids = c_.index[(c_ > 0).sum(axis=1) >= 2].drop(-1, errors="ignore")
    return ((lab == -1) | np.isin(lab, mixed_ids))[top].mean()


print("brightest 10% of train images that are noise or in a mixed cluster:")
for name, lab_ in [("before lighting fix", improved.labels_), ("after lighting fix", lighting.labels_)]:
    print(f"  {name:20s} {left_out_or_mixed(lab_):.0%}")

p1a = np.where(y_train == person_ids.index("1a"))[0]
p1a = p1a[np.argsort(bright_train[p1a])]                       # dark -> bright
fig, axes = plt.subplots(2, len(p1a), figsize=(1.15 * len(p1a), 3.6))
for r, (name, lab_) in enumerate([("before", improved.labels_), ("after", lighting.labels_)]):
    for c, i in enumerate(p1a):
        axes[r, c].imshow(faces_train[i], cmap="gray")
        axes[r, c].set_title("noise" if lab_[i] == -1 else f"c{lab_[i]}", fontsize=7,
                             color="red" if lab_[i] == -1 else "black")
        axes[r, c].axis("off")
    axes[r, 0].text(-0.3, 0.5, name, transform=axes[r, 0].transAxes, ha="right", va="center")
plt.suptitle("Person 1a, darkest to brightest: cluster id before vs after the lighting fix")
plt.tight_layout(rect=(0.04, 0, 1, 1))
plt.show()
for name, lab_ in [("before", improved.labels_), ("after", lighting.labels_)]:
    k = lab_[p1a]
    print(f"1a {name}: {len(set(k) - {-1})} clusters, {np.sum(k == -1)} noise")


# **Observations - lighting fix**
# - Equalisation brings every image to mean brightness ~0.50 (before: 0.21 to 0.56). The brightest images are 1a's frontal shots, the darkest are 1l's profiles. Side effect: very dark images become grainy (1l's hair).
# - Training on train only: test ARI 0.71 (before 0.74). Nearby eps values give 0.70-0.73, so this is **within noise** - no clear gain.
# - Clustering all images: test ARI **0.81 -> 0.88**, the best result in this notebook.
# - The check works: of the brightest 10% of photos, **30%** were noise or in a mixed cluster before, only **8%** after.
# - 1a is the exception: before it was one cluster, after the fix its bright frontal shots form their own cluster, so 1a is split in two.

# ### 4.8 Clusters that contain more than one person (after the lighting fix)
# 
# Face examples of every mixed cluster, then a chart of what **every** cluster contains, sorted from fewest to most people.


final = lighting.labels_
ct_f = pd.crosstab(final, y_train).drop(index=-1, errors="ignore")
n_people = (ct_f > 0).sum(axis=1)
size_f = ct_f.sum(axis=1)
multi = n_people[n_people >= 2].index

rows = []
for k in sorted(multi, key=lambda k: (n_people[k], size_f[k])):
    idx = np.where(final == k)[0]
    who = ", ".join(f"{person_ids[p]} x{ct_f.loc[k, p]}" for p in ct_f.columns[ct_f.loc[k] > 0])
    rows.append((f"cluster {k}\n{n_people[k]} people\n{who}", idx))
show_faces(rows, "Clusters with more than one person (title = true person)")


order = sorted(ct_f.index, key=lambda k: (n_people[k], size_f[k]))
colors = plt.cm.tab20(np.arange(20))
fig, axes = plt.subplots(1, 2, figsize=(16, max(6, 0.28 * len(order))),
                         gridspec_kw={"width_ratios": [3, 1]})
left = np.zeros(len(order))
for p in range(20):
    vals = ct_f.loc[order, p].values if p in ct_f.columns else np.zeros(len(order))
    axes[0].barh(range(len(order)), vals, left=left, color=colors[p], label=person_ids[p])
    left += vals
for i, k in enumerate(order):
    axes[0].text(left[i] + 0.3, i, f"{n_people[k]} {'person' if n_people[k] == 1 else 'people'}",
                 va="center", fontsize=7)
axes[0].set_yticks(range(len(order)))
axes[0].set_yticklabels([f"cluster {k}" for k in order], fontsize=7)
axes[0].set_xlabel("number of images (colour = true person)")
axes[0].set_title("What each cluster contains, sorted by number of people")
axes[0].legend(ncol=2, fontsize=7, loc="upper right", title="person")
axes[0].invert_yaxis()                                         # top = fewest people

counts = n_people.value_counts().sort_index()
axes[1].bar(counts.index.astype(str), counts.values, color="#4c72b0")
for x_, v in zip(counts.index.astype(str), counts.values):
    axes[1].text(x_, v + 0.3, str(v), ha="center")
axes[1].set_xlabel("people in the cluster")
axes[1].set_ylabel("number of clusters")
axes[1].set_title("How many clusters hold 1, 2, 3... people")
plt.tight_layout()
plt.show()


# **Observations - mixed clusters**
# - After the lighting fix only **3 of 39** clusters contain more than one person (before: 5). Two hold 2 people, one holds 3.
# - All three are look-alikes: 1g + 1t (two women, similar hair), 1o + 1q (similar men), and 1r with a few images of 1p and 1c.
# - The other 36 clusters each contain a single person.

# ### 4.9 DBSCAN: comparison of every step (test set)


results = pd.DataFrame([
    summary("1. baseline (euclidean, chosen by train ARI)", y_test, base_test),
    summary("2. cosine + min_samples=2", y_test, imp_test),
    summary("3. + lighting fix", y_test, light_test),
    summary("4. cosine + min_samples=2, all images", y_all[test_idx], all_lab[test_idx]),
    summary("5. + lighting fix, all images", y_all[test_idx], light_all[test_idx]),
])
print(results.to_string(index=False))

plt.figure(figsize=(11, 4))
plt.bar(range(len(results)), results["ARI"], color=["#9e9e9e", "#4c72b0", "#dd8452", "#4c72b0", "#dd8452"])
for i, v in enumerate(results["ARI"]):
    plt.text(i, v + 0.01, f"{v:.2f}", ha="center")
plt.xticks(range(len(results)), ["baseline", "cosine +\nms=2", "+ lighting\nfix",
                                 "cosine + ms=2\n(all images)", "+ lighting fix\n(all images)"])
plt.ylabel("test ARI")
plt.ylim(0, 1)
plt.title("Autoencoder + DBSCAN: effect of each step on the test set")
plt.grid(axis="y", alpha=0.3)
plt.show()


# ## 5. Conclusions
# 
# **Test-set results (ARI)**
# 
# | Method | Test ARI |
# |---|---|
# | PCA (95) + K-Means, from the original notebook | 0.27 |
# | Autoencoder + K-Means (k = 20) | 0.26 |
# | Autoencoder + K-Means, best variant (cosine, k = 30) | 0.35 |
# | Autoencoder + DBSCAN, baseline | 0.50 |
# | Autoencoder + DBSCAN, cosine + min_samples = 2 | 0.74 |
# | + clustering all 565 images | 0.81 |
# | + lighting fix, all images | **0.88** |
# 
# **Key points**
# 1. **The autoencoder compresses better than PCA**: ~35% lower reconstruction error with the same 32 numbers.
# 2. **Pose is the main problem.** A face changes more when the head turns than between two people. K-Means groups by pose; DBSCAN splits people into profile and frontal pieces.
# 3. **DBSCAN beats K-Means** because each person is a chain of gradually turning faces. DBSCAN follows the chain; K-Means cuts it into round blobs.
# 4. **The biggest gains came from how DBSCAN measures distance** (cosine) and links points (min_samples = 2), not from a new model.
# 5. **Lighting** is now handled; the remaining errors are pose splits and a few look-alike merges.
# 
# **Limitations**
# - eps was chosen using validation labels; silhouette alone would pick a worse setting.
# - The test set is only 85 images, so differences under ~0.05 ARI are noise.
# - Even after tuning, one eps can keep only about 5-7 of the 20 people perfectly whole and separate, so DBSCAN tops out around 0.8-0.9 on this data.
# - Numbers can shift slightly between machines and TensorFlow versions.
