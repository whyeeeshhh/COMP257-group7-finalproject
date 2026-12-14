# -*- coding: utf-8 -*-
"""
Created on Sun Dec 03 17:54:04 2026

@author: Abdallah Divker
"""

import numpy as np
import matplotlib.pyplot as plt
import os
import pandas as pd

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score
)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input,
    Conv2D,
    MaxPooling2D,
    Flatten,
    Dense,
    Dropout,
    LSTM,
    GRU
)
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)
from minisom import MiniSom

os.makedirs("models", exist_ok=True)
os.makedirs("results/neural_network", exist_ok=True)

# Load the existing stratified dataset
data = np.load("data/processed/umist_split.npz")

X_train = data["X_train"]
X_val = data["X_val"]
X_test = data["X_test"]

y_train = data["y_train"]
y_val = data["y_val"]
y_test = data["y_test"]

# Reshape flattened images into grayscale image format
X_train = X_train.reshape(-1, 112, 92, 1)
X_val = X_val.reshape(-1, 112, 92, 1)
X_test = X_test.reshape(-1, 112, 92, 1)

print("Training images:", X_train.shape)
print("Validation images:", X_val.shape)
print("Testing images:", X_test.shape)

print("\nPixel value range:")
print("Minimum:", X_train.min())
print("Maximum:", X_train.max())

print("\nNumber of classes:", len(np.unique(y_train)))

fig, axes = plt.subplots(2, 5, figsize=(12, 6))

for i, ax in enumerate(axes.flat):
    ax.imshow(X_train[i].squeeze(), cmap="gray")
    ax.set_title(f"Person {y_train[i]}")
    ax.axis("off")

plt.suptitle("Sample UMIST Training Images")
plt.tight_layout()
plt.show()

## CNN

# Define the CNN architecture
cnn_model = Sequential()
cnn_model.add(Input(shape=(112, 92, 1)))

# First convolutional block
cnn_model.add(Conv2D(32, (3, 3), activation="relu", padding="same"))
cnn_model.add(MaxPooling2D((2, 2)))

# Second convolutional block
cnn_model.add(Conv2D(64, (3, 3), activation="relu", padding="same"))
cnn_model.add(MaxPooling2D((2, 2)))

# Third convolutional block
cnn_model.add(Conv2D(128, (3, 3), activation="relu", padding="same"))
cnn_model.add(MaxPooling2D((2, 2)))

# Classification layers
cnn_model.add(Flatten())
cnn_model.add(Dense(128, activation="relu"))
cnn_model.add(Dropout(0.5))

# Output: 20 identity classes
cnn_model.add(Dense(20, activation="softmax"))

# Display architecture
cnn_model.summary()

cnn_model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True
)

history = cnn_model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=100,
    batch_size=16,
    callbacks=[early_stopping],
    verbose=1
)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Accuracy
axes[0].plot(history.history["accuracy"], label="Training Accuracy")
axes[0].plot(history.history["val_accuracy"], label="Validation Accuracy")
axes[0].set_title("CNN Accuracy")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].legend()
axes[0].grid(True)

# Loss
axes[1].plot(history.history["loss"], label="Training Loss")
axes[1].plot(history.history["val_loss"], label="Validation Loss")
axes[1].set_title("CNN Loss")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.show()

# Evaluate on the test set
test_loss, test_accuracy = cnn_model.evaluate(
    X_test,
    y_test,
    verbose=0
)

print("CNN Test Results")
print("----------------")
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy:.4f}")

# Generate predictions
y_prob = cnn_model.predict(X_test)
y_pred = np.argmax(y_prob, axis=1)

# Classification report
print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        labels=np.arange(20),
        zero_division=0
    )
)

# Confusion matrix
cm = confusion_matrix(
    y_test,
    y_pred,
    labels=np.arange(20)
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=np.arange(20)
)

fig, ax = plt.subplots(figsize=(12, 10))

disp.plot(
    cmap="Blues",
    ax=ax,
    xticks_rotation="vertical",
    colorbar=False
)

plt.title("CNN Test Confusion Matrix")
plt.tight_layout()
fig.savefig(
    "results/neural_network/cnn_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()

cnn_model.save("models/umist_cnn.keras")

# ==========================================
# ANN

# Flatten images for ANN
X_train_ann = X_train.reshape(X_train.shape[0], -1)
X_val_ann = X_val.reshape(X_val.shape[0], -1)
X_test_ann = X_test.reshape(X_test.shape[0], -1)

print("ANN Training:", X_train_ann.shape)
print("ANN Validation:", X_val_ann.shape)
print("ANN Testing:", X_test_ann.shape)

ann_model = Sequential()

# Input layer: 10,304 flattened pixel features
ann_model.add(Input(shape=(10304,)))

# Hidden layer 1
ann_model.add(Dense(256, activation="relu"))
ann_model.add(Dropout(0.4))

# Hidden layer 2
ann_model.add(Dense(128, activation="relu"))
ann_model.add(Dropout(0.3))

# Output layer: 20 identity classes
ann_model.add(Dense(20, activation="softmax"))

ann_model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

ann_model.summary()

ann_early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True
)

ann_history = ann_model.fit(
    X_train_ann,
    y_train,
    validation_data=(X_val_ann, y_val),
    epochs=100,
    batch_size=16,
    callbacks=[ann_early_stopping],
    verbose=1
)

# Accuracy
plt.figure(figsize=(8, 5))
plt.plot(ann_history.history["accuracy"], label="Training Accuracy")
plt.plot(ann_history.history["val_accuracy"], label="Validation Accuracy")
plt.title("ANN Training and Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.show()

# Loss
plt.figure(figsize=(8, 5))
plt.plot(ann_history.history["loss"], label="Training Loss")
plt.plot(ann_history.history["val_loss"], label="Validation Loss")
plt.title("ANN Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.show()

ann_test_loss, ann_test_accuracy = ann_model.evaluate(
    X_test_ann,
    y_test,
    verbose=0
)

print(f"ANN Test Loss: {ann_test_loss:.4f}")
print(f"ANN Test Accuracy: {ann_test_accuracy:.4f}")

ann_y_prob = ann_model.predict(X_test_ann)
ann_y_pred = np.argmax(ann_y_prob, axis=1)

print(classification_report(
    y_test,
    ann_y_pred,
    labels=np.arange(20),
    zero_division=0
))



ann_model_v2 = Sequential()

ann_model_v2.add(Input(shape=(10304,)))

ann_model_v2.add(Dense(128, activation="relu"))
ann_model_v2.add(Dropout(0.3))

ann_model_v2.add(Dense(64, activation="relu"))
ann_model_v2.add(Dropout(0.2))

ann_model_v2.add(Dense(20, activation="softmax"))

ann_model_v2.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

ann_model_v2.summary()
ann_early_stopping_v2 = EarlyStopping(
    monitor="val_loss",
    patience=15,
    restore_best_weights=True
)

ann_history_v2 = ann_model_v2.fit(
    X_train_ann,
    y_train,
    validation_data=(X_val_ann, y_val),
    epochs=150,
    batch_size=16,
    callbacks=[ann_early_stopping_v2],
    verbose=1
)

print("Best validation accuracy:",
      max(ann_history_v2.history["val_accuracy"]))

print("Best validation loss:",
      min(ann_history_v2.history["val_loss"]))

print("Total epochs:",
      len(ann_history_v2.history["loss"]))

ann_v2_test_loss, ann_v2_test_accuracy = ann_model_v2.evaluate(
    X_test_ann,
    y_test,
    verbose=0
)

print(f"ANN V2 Test Loss: {ann_v2_test_loss:.4f}")
print(f"ANN V2 Test Accuracy: {ann_v2_test_accuracy:.4f}")

ann_v2_y_pred = np.argmax(
    ann_model_v2.predict(X_test_ann),
    axis=1
)

print(classification_report(
    y_test,
    ann_v2_y_pred,
    labels=np.arange(20),
    zero_division=0
))

ann_model_v2.save("models/umist_ann_v2.keras")

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(ann_history_v2.history["accuracy"], label="Training Accuracy")
plt.plot(ann_history_v2.history["val_accuracy"], label="Validation Accuracy")
plt.title("ANN V2 - Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(ann_history_v2.history["loss"], label="Training Loss")
plt.plot(ann_history_v2.history["val_loss"], label="Validation Loss")
plt.title("ANN V2 - Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.tight_layout()
plt.show()


## RNN
# Reshape images for LSTM input
X_train_rnn = X_train.reshape(X_train.shape[0], 112, 92)
X_val_rnn = X_val.reshape(X_val.shape[0], 112, 92)
X_test_rnn = X_test.reshape(X_test.shape[0], 112, 92)

print("Training shape:", X_train_rnn.shape)
print("Validation shape:", X_val_rnn.shape)
print("Testing shape:", X_test_rnn.shape)

# Build LSTM model
lstm_model = Sequential()

lstm_model.add(Input(shape=(112, 92)))
lstm_model.add(LSTM(64))
lstm_model.add(Dense(64, activation="relu"))
lstm_model.add(Dropout(0.3))
lstm_model.add(Dense(20, activation="softmax"))

# Compile model
lstm_model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

lstm_model.summary()

early_stopping_lstm = EarlyStopping(
    monitor="val_loss",
    patience=15,
    restore_best_weights=True
)

lstm_history = lstm_model.fit(
    X_train_rnn,
    y_train,
    validation_data=(X_val_rnn, y_val),
    epochs=150,
    batch_size=16,
    callbacks=[early_stopping_lstm],
    verbose=1
)

print("Best validation accuracy:",
      max(lstm_history.history["val_accuracy"]))

print("Best validation loss:",
      min(lstm_history.history["val_loss"]))

print("Total epochs:",
      len(lstm_history.history["loss"]))

lstm_test_loss, lstm_test_accuracy = lstm_model.evaluate(
    X_test_rnn,
    y_test,
    verbose=0
)

print(f"LSTM Test Loss: {lstm_test_loss:.4f}")
print(f"LSTM Test Accuracy: {lstm_test_accuracy:.4f}")

lstm_y_pred = np.argmax(
    lstm_model.predict(X_test_rnn, verbose=0),
    axis=1
)

print(classification_report(
    y_test,
    lstm_y_pred,
    labels=np.arange(20),
    zero_division=0
))

lstm_model.save("models/umist_lstm.keras")

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(lstm_history.history["accuracy"], label="Training Accuracy")
plt.plot(lstm_history.history["val_accuracy"], label="Validation Accuracy")
plt.title("LSTM - Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(lstm_history.history["loss"], label="Training Loss")
plt.plot(lstm_history.history["val_loss"], label="Validation Loss")
plt.title("LSTM - Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.tight_layout()
plt.show()

## GRU
gru_model = Sequential()

gru_model.add(Input(shape=(112, 92)))
gru_model.add(GRU(64))
gru_model.add(Dense(64, activation="relu"))
gru_model.add(Dropout(0.3))
gru_model.add(Dense(20, activation="softmax"))

# Compile model
gru_model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)
gru_model.summary()

early_stopping_gru = EarlyStopping(
    monitor="val_loss",
    patience=15,
    restore_best_weights=True
)

gru_history = gru_model.fit(
    X_train_rnn,
    y_train,
    validation_data=(X_val_rnn, y_val),
    epochs=150,
    batch_size=16,
    callbacks=[early_stopping_gru],
    verbose=1
)

print("Best validation accuracy:",
      max(gru_history.history["val_accuracy"]))

print("Best validation loss:",
      min(gru_history.history["val_loss"]))

print("Total epochs:",
      len(gru_history.history["loss"]))

gru_test_loss, gru_test_accuracy = gru_model.evaluate(
    X_test_rnn,
    y_test,
    verbose=0
)

print(f"GRU Test Loss: {gru_test_loss:.4f}")
print(f"GRU Test Accuracy: {gru_test_accuracy:.4f}")

gru_y_pred = np.argmax(
    gru_model.predict(X_test_rnn, verbose=0),
    axis=1
)

print(classification_report(
    y_test,
    gru_y_pred,
    labels=np.arange(20),
    zero_division=0
))

gru_model.save("models/umist_gru.keras")

## SOM
# Initialize PCA
pca_som = PCA(
    n_components=50,
    random_state=42
)

# Fit PCA using training data only
X_train_som = pca_som.fit_transform(X_train_ann)

# Transform validation and test data
X_val_som = pca_som.transform(X_val_ann)
X_test_som = pca_som.transform(X_test_ann)

print("Training shape:", X_train_som.shape)
print("Validation shape:", X_val_som.shape)
print("Testing shape:", X_test_som.shape)

print(
    "Explained variance:",
    pca_som.explained_variance_ratio_.sum()
)

# Initialize SOM
som_model = MiniSom(
    x=10,
    y=10,
    input_len=50,
    sigma=2.0,
    learning_rate=0.5,
    random_seed=42
)

# Initialize weights using training data
som_model.random_weights_init(X_train_som)

# Train SOM
print("Training SOM...")

som_model.train_random(
    X_train_som,
    num_iteration=10000,
    verbose=True
)

print("SOM training completed.")

plt.figure(figsize=(10, 8))
plt.pcolor(
    som_model.distance_map().T,
    cmap="bone_r"
)

plt.colorbar(label="Distance between neurons")

plt.title("UMIST Faces - SOM U-Matrix")
plt.xlabel("SOM X")
plt.ylabel("SOM Y")
plt.show()

plt.figure(figsize=(12, 10))

# Plot U-Matrix
plt.pcolor(
    som_model.distance_map().T,
    cmap="bone_r",
    alpha=0.7
)

plt.colorbar(label="Distance between neurons")

# Overlay actual identity labels
for i, (x, label) in enumerate(
    zip(X_train_som, y_train)
):
    winner = som_model.winner(x)

    plt.text(
        winner[0] + 0.5,
        winner[1] + 0.5,
        str(label),
        color=plt.cm.tab20(label / 20),
        fontsize=8,
        ha="center",
        va="center"
    )

plt.title("UMIST SOM - Training Identity Distribution")
plt.xlabel("SOM X")
plt.ylabel("SOM Y")

plt.xlim(0, 10)
plt.ylim(0, 10)
plt.show()

# Get winning neuron coordinates
som_train_clusters = np.array([
    som_model.winner(x)
    for x in X_train_som
])
som_test_clusters = np.array([
    som_model.winner(x)
    for x in X_test_som
])

# Convert 2D coordinates into 1D neuron IDs
som_train_labels = (
    som_train_clusters[:, 0] * 10
    + som_train_clusters[:, 1]
)
som_test_labels = (
    som_test_clusters[:, 0] * 10
    + som_test_clusters[:, 1]
)

print("Training cluster assignments:", som_train_labels.shape)
print("Testing cluster assignments:", som_test_labels.shape)

# Training metrics
train_ari = adjusted_rand_score(
    y_train,
    som_train_labels
)
train_nmi = normalized_mutual_info_score(
    y_train,
    som_train_labels
)

# Test metrics
test_ari = adjusted_rand_score(
    y_test,
    som_test_labels
)
test_nmi = normalized_mutual_info_score(
    y_test,
    som_test_labels
)

print("SOM Clustering Evaluation")
print("=" * 45)
print(f"Training ARI: {train_ari:.4f}")
print(f"Training NMI: {train_nmi:.4f}")
print(f"Test ARI:     {test_ari:.4f}")
print(f"Test NMI:     {test_nmi:.4f}")

from collections import Counter, defaultdict

def calculate_cluster_purity(cluster_assignments, true_labels):

    clusters = defaultdict(list)

    for cluster, label in zip(cluster_assignments, true_labels):
        clusters[cluster].append(label)

    total_correct = 0
    total_samples = len(true_labels)

    cluster_results = []

    for cluster, labels in clusters.items():

        label_counts = Counter(labels)

        majority_identity, majority_count = (
            label_counts.most_common(1)[0]
        )

        purity = majority_count / len(labels)

        total_correct += majority_count

        cluster_results.append({
            "Neuron": cluster,
            "Samples": len(labels),
            "Majority Identity": majority_identity,
            "Majority Count": majority_count,
            "Purity": purity,
            "Identity Distribution": dict(label_counts)
        })

    overall_purity = total_correct / total_samples

    cluster_df = pd.DataFrame(cluster_results)

    return overall_purity, cluster_df

# Training purity
train_purity, train_cluster_df = calculate_cluster_purity(
    som_train_labels,
    y_train
)

test_purity, test_cluster_df = calculate_cluster_purity(
    som_test_labels,
    y_test
)

print(f"Training Cluster Purity: {train_purity:.4f}")
print(f"Test Cluster Purity:     {test_purity:.4f}")

print(
    test_cluster_df.sort_values(
        by="Samples",
        ascending=False
    ).reset_index(drop=True)
)

# Unique occupied neurons
train_occupied = len(set(map(tuple, som_train_clusters)))
test_occupied = len(set(map(tuple, som_test_clusters)))

total_neurons = 10 * 10

print("SOM Grid:", "10 x 10")
print("Total Neurons:", total_neurons)

print(
    f"Training Occupied Neurons: "
    f"{train_occupied}/{total_neurons}"
)

print(
    f"Test Occupied Neurons: "
    f"{test_occupied}/{total_neurons}"
)

print(
    f"Training Empty Neurons: "
    f"{total_neurons - train_occupied}"
)

print(
    f"Test Empty Neurons: "
    f"{total_neurons - test_occupied}"
)

# Create 10x10 occupancy matrix
occupancy_map = np.zeros((10, 10))

for x, y in som_train_clusters:
    occupancy_map[x, y] += 1

plt.figure(figsize=(10, 8))

plt.imshow(
    occupancy_map.T,
    origin="lower",
    cmap="viridis"
)

plt.colorbar(label="Number of Images")
plt.title("UMIST SOM - Training Neuron Occupancy")
plt.xlabel("SOM X")
plt.ylabel("SOM Y")

plt.xticks(range(10))
plt.yticks(range(10))
plt.show()

identity_map = np.full((10, 10), "", dtype=object)

for _, row in train_cluster_df.iterrows():
    neuron_id = int(row["Neuron"])
    x = neuron_id // 10
    y = neuron_id % 10

    identity_map[x, y] = (
        f'{row["Majority Identity"]}\n'
        f'({row["Samples"]})'
    )

plt.figure(figsize=(12, 10))

plt.imshow(
    occupancy_map.T,
    origin="lower",
    cmap="viridis",
    alpha=0.5
)

for x in range(10):
    for y in range(10):

        if occupancy_map[x, y] > 0:

            plt.text(
                x,
                y,
                identity_map[x, y],
                ha="center",
                va="center",
                color="white",
                fontsize=8
            )

plt.colorbar(label="Number of Images")
plt.title("UMIST SOM - Dominant Identity per Neuron")
plt.xlabel("SOM X")
plt.ylabel("SOM Y")

plt.xticks(range(10))
plt.yticks(range(10))

plt.show()

som_results = pd.DataFrame({
    "Metric": [
        "Adjusted Rand Index (ARI)",
        "Normalized Mutual Information (NMI)",
        "Cluster Purity",
        "Occupied Neurons"
    ],

    "Training": [
        train_ari,
        train_nmi,
        train_purity,
        train_occupied
    ],

    "Testing": [
        test_ari,
        test_nmi,
        test_purity,
        test_occupied
    ]
})

print(som_results)