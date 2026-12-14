"""
COMP 257 - Group 7 - Final Project
Final face recognition model (CNN)

- uses the split from data_preparation.py and the StandardScaler fitted on train
- search on the validation set: learning rate x augmentation, then batch size
- the best model is evaluated on validation and test (accuracy, precision, recall, F1)
- second version of the same CNN that also gets the K-Means centroid distances
  (PCA 95% -> K-Means k=20) as extra input, to see if cluster features help

Run data_preparation.py first.
"""

import os
import time

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["OMP_NUM_THREADS"] = "2"

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.preprocessing import StandardScaler
from tensorflow import keras
from tensorflow.keras import layers, regularizers

H, W = 112, 92
N_CLASSES = 20
SEED = 42
MAX_EPOCHS = 60
OUT_DIR = "results/final_classifier"
PERSON_IDS = [f"1{c}" for c in "abcdefghijklmnopqrst"]

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs("models", exist_ok=True)


# data

data = np.load("data/processed/umist_split.npz")
scaler = joblib.load("models/pixel_scaler.joblib")

y_train, y_val, y_test = data["y_train"], data["y_val"], data["y_test"]
X_train = scaler.transform(data["X_train"]).reshape(-1, H, W, 1).astype(np.float32)
X_val = scaler.transform(data["X_val"]).reshape(-1, H, W, 1).astype(np.float32)
X_test = scaler.transform(data["X_test"]).reshape(-1, H, W, 1).astype(np.float32)

# unscaled copies, only for showing the faces in plots
raw_test = data["X_test"].reshape(-1, H, W)

print("train", X_train.shape, " val", X_val.shape, " test", X_test.shape)


# model

def conv_block(x, filters, l2):
    x = layers.Conv2D(filters, 3, padding="same", activation="relu",
                      kernel_regularizer=regularizers.l2(l2))(x)
    return layers.MaxPooling2D(2)(x)


def build_cnn(lr, augment, l2=1e-4, dropout=0.5, n_extra=0):
    img_in = keras.Input(shape=(H, W, 1), name="image")
    x = img_in
    if augment:
        # small shifts / rotations / zoom, the faces are already cropped and centred
        x = layers.RandomTranslation(0.05, 0.05, fill_mode="nearest")(x)
        x = layers.RandomRotation(0.03, fill_mode="nearest")(x)
        x = layers.RandomZoom(0.05, fill_mode="nearest")(x)

    for filters in (32, 64, 128, 128):
        x = conv_block(x, filters, l2)       # 112x92 -> 56x46 -> 28x23 -> 14x11 -> 7x5

    x = layers.Flatten()(x)
    inputs = [img_in]
    if n_extra:
        extra_in = keras.Input(shape=(n_extra,), name="cluster_distances")
        x = layers.Concatenate()([x, extra_in])
        inputs.append(extra_in)

    x = layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(l2))(x)
    x = layers.Dropout(dropout)(x)
    out = layers.Dense(N_CLASSES, activation="softmax")(x)

    model = keras.Model(inputs if n_extra else img_in, out)
    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def callbacks():
    return [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=10,
                                      restore_best_weights=True, start_from_epoch=10),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                          patience=5, min_lr=1e-5),
    ]


def scores(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


# hyperparameter search (chosen on validation only, test is not touched here)

# stage 1: learning rate x augmentation at batch 32
# stage 2: batch 16 with the best stage 1 settings
search_rows = []
best = None


class Progress(keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        if (epoch + 1) % 5 == 0:
            print(f"  epoch {epoch + 1}: val acc {logs['val_accuracy']:.3f}", flush=True)


def run(cfg):
    global best
    keras.utils.set_random_seed(SEED)
    model = build_cnn(cfg["lr"], cfg["augment"])
    start = time.time()
    hist = model.fit(X_train, y_train, validation_data=(X_val, y_val),
                     epochs=MAX_EPOCHS, batch_size=cfg["batch"],
                     callbacks=callbacks() + [Progress()], verbose=0)
    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
    row = {**cfg, "epochs_run": len(hist.history["loss"]),
           "val_loss": val_loss, "val_accuracy": val_acc,
           "minutes": (time.time() - start) / 60}
    search_rows.append(row)
    print(f"lr={cfg['lr']:.0e} batch={cfg['batch']:2d} augment={cfg['augment']!s:5s} "
          f"-> val acc {val_acc:.3f}  val loss {val_loss:.3f}  ({row['epochs_run']} epochs)")

    # higher val accuracy wins, lower val loss breaks ties
    if best is None or (val_acc, -val_loss) > (best["val_accuracy"], -best["val_loss"]):
        best = {**row, "model": model, "history": hist.history}


for lr in (1e-3, 3e-4):
    for aug in (False, True):
        run({"lr": lr, "batch": 32, "augment": aug})
run({"lr": best["lr"], "batch": 16, "augment": best["augment"]})

search_df = pd.DataFrame(search_rows)
search_df.to_csv(f"{OUT_DIR}/hyperparameter_search.csv", index=False)
print("\nbest config:", {k: best[k] for k in ("lr", "batch", "augment", "epochs_run")})

model = best["model"]
model.save("models/umist_cnn_final.keras")

with open(f"{OUT_DIR}/cnn_architecture.txt", "w", encoding="utf-8") as f:
    model.summary(print_fn=lambda line: f.write(line + "\n"))
model.summary()

labels = [f"lr {r.lr:.0e}\nbs {r.batch}\n{'aug' if r.augment else 'no aug'}" for r in search_df.itertuples()]
plt.figure(figsize=(11, 4))
plt.bar(range(len(search_df)), search_df["val_accuracy"], color="steelblue")
for i, v in enumerate(search_df["val_accuracy"]):
    plt.text(i, v + 0.01, f"{v:.2f}", ha="center")
plt.xticks(range(len(search_df)), labels, fontsize=8)
plt.ylim(0, 1.05)
plt.ylabel("validation accuracy")
plt.title("CNN hyperparameter search")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/hyperparameter_search.png", dpi=150)
plt.show()


# training curves of the chosen model

h = best["history"]
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(h["accuracy"], label="train")
axes[0].plot(h["val_accuracy"], label="validation")
axes[0].set_title("accuracy")
axes[1].plot(h["loss"], label="train")
axes[1].plot(h["val_loss"], label="validation")
axes[1].set_title("loss")
for ax in axes:
    ax.set_xlabel("epoch")
    ax.legend()
    ax.grid(alpha=0.3)
plt.suptitle("final CNN training curves")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/training_curves.png", dpi=150)
plt.show()


# evaluation on validation and test

val_pred = model.predict(X_val, verbose=0).argmax(axis=1)
test_prob = model.predict(X_test, verbose=0)
test_pred = test_prob.argmax(axis=1)

metrics = pd.DataFrame({"validation": scores(y_val, val_pred),
                        "test": scores(y_test, test_pred)}).T
print("\nfinal CNN")
print(metrics.round(4))

report = classification_report(y_test, test_pred, labels=np.arange(N_CLASSES),
                               target_names=PERSON_IDS, zero_division=0)
print(report)
with open(f"{OUT_DIR}/test_classification_report.txt", "w", encoding="utf-8") as f:
    f.write(report)

cm = confusion_matrix(y_test, test_pred, labels=np.arange(N_CLASSES))
fig, ax = plt.subplots(figsize=(9, 8))
ConfusionMatrixDisplay(cm, display_labels=PERSON_IDS).plot(ax=ax, cmap="Blues", colorbar=False)
ax.set_title("final CNN - test confusion matrix")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/test_confusion_matrix.png", dpi=150)
plt.show()

# sample test images with true and predicted labels (wrong ones first, then random correct ones)
rng = np.random.RandomState(SEED)
wrong = np.where(test_pred != y_test)[0]
right = rng.permutation(np.where(test_pred == y_test)[0])
show = np.concatenate([wrong, right])[:18]

fig, axes = plt.subplots(3, 6, figsize=(13, 8))
for ax, idx in zip(axes.flat, show):
    ok = test_pred[idx] == y_test[idx]
    ax.imshow(raw_test[idx], cmap="gray")
    ax.set_title(f"true {PERSON_IDS[y_test[idx]]} / pred {PERSON_IDS[test_pred[idx]]}\n"
                 f"conf {test_prob[idx].max():.2f}",
                 color="green" if ok else "red", fontsize=9)
    ax.axis("off")
for ax in axes.flat[len(show):]:
    ax.axis("off")
plt.suptitle(f"test predictions ({len(wrong)} wrong out of {len(y_test)}, wrong ones shown first in red)")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/sample_test_predictions.png", dpi=150)
plt.show()


# same CNN + K-Means centroid distances as an extra input

pca = PCA(n_components=0.95, random_state=SEED).fit(data["X_train"])
kmeans = KMeans(n_clusters=20, n_init=10, random_state=SEED).fit(pca.transform(data["X_train"]))
dist_scaler = StandardScaler().fit(kmeans.transform(pca.transform(data["X_train"])))


def cluster_features(X_flat):
    return dist_scaler.transform(kmeans.transform(pca.transform(X_flat))).astype(np.float32)


D_train = cluster_features(data["X_train"])
D_val = cluster_features(data["X_val"])
D_test = cluster_features(data["X_test"])
print("\ncluster distance features:", D_train.shape, f"(PCA kept {pca.n_components_} components)")

keras.utils.set_random_seed(SEED)
cluster_model = build_cnn(best["lr"], best["augment"], n_extra=D_train.shape[1])
cluster_hist = cluster_model.fit([X_train, D_train], y_train,
                                 validation_data=([X_val, D_val], y_val),
                                 epochs=MAX_EPOCHS, batch_size=best["batch"],
                                 callbacks=callbacks(), verbose=0)
cluster_model.save("models/umist_cnn_cluster_features.keras")

c_val_pred = cluster_model.predict([X_val, D_val], verbose=0).argmax(axis=1)
c_test_pred = cluster_model.predict([X_test, D_test], verbose=0).argmax(axis=1)

comparison = pd.DataFrame({
    ("CNN", "validation"): scores(y_val, val_pred),
    ("CNN", "test"): scores(y_test, test_pred),
    ("CNN + cluster distances", "validation"): scores(y_val, c_val_pred),
    ("CNN + cluster distances", "test"): scores(y_test, c_test_pred),
}).T
comparison.index.names = ["model", "split"]
print("\n", comparison.round(4))
comparison.to_csv(f"{OUT_DIR}/final_metrics.csv")

ax = comparison.xs("test", level="split").T.plot(kind="bar", figsize=(8, 4), rot=0,
                                                 color=["steelblue", "#dd8452"])
ax.set_ylim(0, 1.05)
ax.set_ylabel("score (macro average)")
ax.set_title("test set: CNN with and without cluster features")
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/cluster_feature_comparison.png", dpi=150)
plt.show()

print("\nsaved models to models/ and results to", OUT_DIR)


# simple block diagram of the final CNN for the report

from matplotlib.patches import FancyBboxPatch

blocks = [
    ("Input\n112x92x1", "#d9d9d9"),
    ("Augment\nshift/rotate/zoom", "#d9d9d9"),
    ("Conv 32 + ReLU\nMaxPool\n56x46", "#9ecae1"),
    ("Conv 64 + ReLU\nMaxPool\n28x23", "#9ecae1"),
    ("Conv 128 + ReLU\nMaxPool\n14x11", "#6baed6"),
    ("Conv 128 + ReLU\nMaxPool\n7x5", "#6baed6"),
    ("Flatten\n4480", "#fdd0a2"),
    ("Dense 128\nReLU", "#fdae6b"),
    ("Dropout\n0.5", "#fdae6b"),
    ("Dense 20\nsoftmax", "#a1d99b"),
]
fig, ax = plt.subplots(figsize=(15, 2.6))
w, gap = 1.25, 0.25
for i, (text, colour) in enumerate(blocks):
    x = i * (w + gap)
    ax.add_patch(FancyBboxPatch((x, 0), w, 1.4, boxstyle="round,pad=0.03", fc=colour, ec="black"))
    ax.text(x + w / 2, 0.7, text, ha="center", va="center", fontsize=9)
    if i < len(blocks) - 1:
        ax.annotate("", xy=(x + w + gap, 0.7), xytext=(x + w, 0.7), arrowprops=dict(arrowstyle="->"))
ax.text(len(blocks) * (w + gap) / 2, -0.35,
        "all conv and dense layers use L2 = 1e-4, augmentation only runs during training", ha="center", fontsize=9)
ax.set_xlim(-0.1, len(blocks) * (w + gap))
ax.set_ylim(-0.6, 1.6)
ax.axis("off")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/cnn_architecture.png", dpi=150)
plt.show()
