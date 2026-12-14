"""
COMP 257 - Group 7 - Final Project
Data preparation and splitting

- loads umist_cropped.mat into a pandas DataFrame (one row per image)
- removes the 10 exact duplicate images found in person 1b
- stratified 70 / 15 / 15 train / validation / test split
- fits a StandardScaler on the training set only and applies it to val / test

Outputs
- data/processed/umist_split.npz   pixels in 0-1, used by every other script
- models/pixel_scaler.joblib       StandardScaler fitted on the training pixels
- results/data_preparation/*.png
"""

import hashlib
import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

H, W = 112, 92
SEED = 42
OUT_DIR = "results/data_preparation"

os.makedirs("data/processed", exist_ok=True)
os.makedirs("models", exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)


# 1. load the .mat file into a DataFrame

data = loadmat("umist_cropped.mat")
faces = data["facedat"]       # 1 x 20 cells, each one is 112 x 92 x n_images
names = data["dirnames"]      # folder name of each person (1a, 1b, ...)
person_ids = [str(n[0]) for n in names[0]]

rows = []
for label in range(faces.shape[1]):
    imgs = faces[0, label]
    for j in range(imgs.shape[2]):
        rows.append({
            "image": imgs[:, :, j],
            "label": label,
            "person_id": person_ids[label],
            "frame": j,
        })

df = pd.DataFrame(rows)
df["mean_px"] = df["image"].apply(np.mean)
df["md5"] = df["image"].apply(lambda img: hashlib.md5(img.tobytes()).hexdigest())

print("DataFrame shape:", df.shape)
print(df[["label", "person_id", "frame", "mean_px"]].head())
print("\nimages per person:")
print(df["person_id"].value_counts().sort_index().to_string())

# a few labelled samples to confirm images and labels line up
fig, axes = plt.subplots(2, 10, figsize=(15, 4))
for label, ax in enumerate(axes.flat):
    row = df[df["label"] == label].iloc[len(df[df["label"] == label]) // 2]
    ax.imshow(row["image"], cmap="gray")
    ax.set_title(f"{row['person_id']} (label {label})", fontsize=8)
    ax.axis("off")
plt.suptitle("one sample image per person with its label")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/sample_images.png", dpi=150)
plt.show()


# 2. remove exact duplicates (10 copies inside person 1b, see the EDA notebook)

dups = df["md5"].duplicated(keep="first")
print("\nexact duplicates removed:", dups.sum())
df = df[~dups].reset_index(drop=True)
print("images left:", len(df))


# 3. stratified 70 / 15 / 15 split

X = np.stack(df["image"].values).reshape(len(df), -1).astype(np.float32) / 255.0
y = df["label"].values

X_train, X_tmp, y_train, y_tmp = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=SEED)
X_val, X_test, y_val, y_test = train_test_split(
    X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=SEED)

print("\ntrain:", X_train.shape, " val:", X_val.shape, " test:", X_test.shape)

split_counts = pd.DataFrame({
    "train": np.bincount(y_train, minlength=20),
    "validation": np.bincount(y_val, minlength=20),
    "test": np.bincount(y_test, minlength=20),
}, index=person_ids)
print(split_counts.T.to_string())
split_counts.to_csv(f"{OUT_DIR}/split_counts.csv")

# share of each person inside each subset - stratification keeps these lines on top of each other
share = split_counts / split_counts.sum()

fig, axes = plt.subplots(1, 2, figsize=(15, 4.5))
split_counts.plot(kind="bar", ax=axes[0], color=["#4c72b0", "#dd8452", "#55a868"], width=0.8)
axes[0].set_title("images per person in each subset")
axes[0].set_xlabel("person")
axes[0].set_ylabel("# images")
axes[0].tick_params(axis="x", rotation=0)
for col, colour in zip(share.columns, ["#4c72b0", "#dd8452", "#55a868"]):
    axes[1].plot(share.index, share[col] * 100, marker="o", label=col, color=colour)
axes[1].set_title("% of each subset that belongs to each person")
axes[1].set_xlabel("person")
axes[1].set_ylabel("% of subset")
axes[1].legend()
axes[1].grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/split_distribution.png", dpi=150)
plt.show()


# 4. normalisation - fit on train only, then transform val / test with the same scaler

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_val_s = scaler.transform(X_val)
X_test_s = scaler.transform(X_test)

print("\nafter scaling")
for name, A in [("train", X_train_s), ("val", X_val_s), ("test", X_test_s)]:
    print(f"{name:5s} mean {A.mean():+.3f}  std {A.std():.3f}")

joblib.dump(scaler, "models/pixel_scaler.joblib")

np.savez_compressed(
    "data/processed/umist_split.npz",
    X_train=X_train, X_val=X_val, X_test=X_test,
    y_train=y_train, y_val=y_val, y_test=y_test)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
axes[0].hist(X_train.ravel(), bins=60, color="gray")
axes[0].set_title("train pixels before scaling (0-1)")
axes[1].hist(X_train_s.ravel(), bins=60, color="steelblue")
axes[1].set_title("train pixels after StandardScaler")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/scaling_histograms.png", dpi=150)
plt.show()

print("\nsaved split files to data/processed/ and scaler to models/pixel_scaler.joblib")
