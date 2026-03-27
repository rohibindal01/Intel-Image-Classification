"""
Deep Learning Project for GitHub
Project: Scene Classification using Transfer Learning on the Kaggle Intel Image Classification Dataset

Dataset:
https://www.kaggle.com/datasets/puneet6060/intel-image-classification

How to run:
1. pip install -r requirements.txt
2. Authenticate Kaggle:
   - Option A: place kaggle.json in ~/.kaggle/kaggle.json
   - Option B: set environment variable KAGGLE_API_TOKEN
3. python train.py

Outputs are saved in:
- artifacts/
- artifacts/best_model.keras
- artifacts/training_history.png
- artifacts/confusion_matrix.png
- artifacts/classification_report.txt
- artifacts/label_mapping.json
- artifacts/sample_predictions.png
"""

from __future__ import annotations

import json
import os
import random
import shutil
from pathlib import Path
from typing import List, Optional, Tuple

import kagglehub
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

# -----------------------------
# Configuration
# -----------------------------
SEED = 42
IMG_SIZE = (160, 160)
BATCH_SIZE = 32
INITIAL_EPOCHS = 5
FINE_TUNE_EPOCHS = 5
LEARNING_RATE = 1e-3
FINE_TUNE_LR = 1e-5
VAL_SPLIT = 0.2
DATASET_HANDLE = "puneet6060/intel-image-classification"
ARTIFACTS_DIR = Path("artifacts")
AUTOTUNE = tf.data.AUTOTUNE

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


# -----------------------------
# Utility functions
# -----------------------------
def is_image_file(path: Path) -> bool:
    return path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}


def count_images_in_directory(directory: Path) -> int:
    return sum(1 for p in directory.rglob("*") if p.is_file() and is_image_file(p))


def get_class_subdirs(directory: Path) -> List[Path]:
    if not directory.exists() or not directory.is_dir():
        return []
    subdirs = [d for d in directory.iterdir() if d.is_dir()]
    valid_subdirs = [d for d in subdirs if count_images_in_directory(d) > 0]
    return sorted(valid_subdirs)


def score_candidate_directory(directory: Path) -> int:
    """
    Higher score means more likely to be a class-directory root.
    """
    class_dirs = get_class_subdirs(directory)
    if len(class_dirs) < 2:
        return -1

    score = 0
    score += len(class_dirs) * 10
    score += min(count_images_in_directory(directory) // 100, 100)

    name = directory.name.lower()
    if "train" in name:
        score += 50
    if "test" in name:
        score += 40
    if "val" in name or "valid" in name:
        score += 30

    return score


def find_best_split_dirs(root: Path) -> Tuple[Optional[Path], Optional[Path]]:
    """
    Tries to find the best training and test/validation directories automatically.
    """
    all_dirs = [p for p in root.rglob("*") if p.is_dir()]
    candidates = []

    for d in all_dirs:
        score = score_candidate_directory(d)
        if score >= 0:
            candidates.append((d, score, d.name.lower()))

    if not candidates:
        return None, None

    train_dir = None
    test_dir = None

    # Prefer explicit train/test folders
    train_candidates = sorted(
        [c for c in candidates if "train" in c[2]],
        key=lambda x: x[1],
        reverse=True,
    )
    test_candidates = sorted(
        [c for c in candidates if ("test" in c[2] or "val" in c[2] or "valid" in c[2])],
        key=lambda x: x[1],
        reverse=True,
    )

    if train_candidates:
        train_dir = train_candidates[0][0]

    if test_candidates:
        # Avoid picking same dir as train
        for item in test_candidates:
            if item[0] != train_dir:
                test_dir = item[0]
                break

    # If still missing, fallback to top scored distinct candidates
    if train_dir is None:
        sorted_candidates = sorted(candidates, key=lambda x: x[1], reverse=True)
        train_dir = sorted_candidates[0][0]

    if test_dir is None:
        sorted_candidates = sorted(candidates, key=lambda x: x[1], reverse=True)
        for item in sorted_candidates:
            if item[0] != train_dir:
                test_dir = item[0]
                break

    return train_dir, test_dir


def plot_training_history(history_1, history_2, output_path: Path) -> None:
    acc = history_1.history.get("accuracy", [])
    val_acc = history_1.history.get("val_accuracy", [])
    loss = history_1.history.get("loss", [])
    val_loss = history_1.history.get("val_loss", [])

    if history_2 is not None:
        acc += history_2.history.get("accuracy", [])
        val_acc += history_2.history.get("val_accuracy", [])
        loss += history_2.history.get("loss", [])
        val_loss += history_2.history.get("val_loss", [])

    epochs_range = range(1, len(acc) + 1)

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label="Train Accuracy")
    plt.plot(epochs_range, val_acc, label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training and Validation Accuracy")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label="Train Loss")
    plt.plot(epochs_range, val_loss, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_confusion_matrix(cm: np.ndarray, class_names: List[str], output_path: Path) -> None:
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation="nearest")
    plt.title("Confusion Matrix")
    plt.colorbar()

    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45, ha="right")
    plt.yticks(tick_marks, class_names)

    threshold = cm.max() / 2.0 if cm.size > 0 else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j,
                i,
                format(cm[i, j], "d"),
                horizontalalignment="center",
                color="white" if cm[i, j] > threshold else "black",
            )

    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def save_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    output_path: Path,
) -> None:
    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report)
    print("\nClassification Report:\n")
    print(report)


def plot_sample_predictions(
    model: tf.keras.Model,
    dataset: tf.data.Dataset,
    class_names: List[str],
    output_path: Path,
    num_images: int = 9,
) -> None:
    images_collected = []
    labels_collected = []

    for images, labels in dataset.take(1):
        images_collected = images.numpy()
        labels_collected = labels.numpy()

    if len(images_collected) == 0:
        return

    preds = model.predict(images_collected[:num_images], verbose=0)
    pred_classes = np.argmax(preds, axis=1)

    plt.figure(figsize=(12, 12))
    for i in range(min(num_images, len(images_collected))):
        plt.subplot(3, 3, i + 1)
        img = images_collected[i].astype("uint8")
        true_label = class_names[int(labels_collected[i])]
        pred_label = class_names[int(pred_classes[i])]
        plt.imshow(img)
        plt.title(f"True: {true_label}\nPred: {pred_label}")
        plt.axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


# -----------------------------
# Data loading
# -----------------------------
print("Downloading dataset from Kaggle...")
dataset_root = Path(kagglehub.dataset_download(DATASET_HANDLE))
print(f"Dataset downloaded to: {dataset_root.resolve()}")

train_dir, test_dir = find_best_split_dirs(dataset_root)

if train_dir is None:
    raise FileNotFoundError(
        "Could not find a valid training directory with class subfolders in the downloaded dataset."
    )

print(f"Detected training directory: {train_dir}")
print(f"Detected test/validation directory: {test_dir if test_dir else 'Not found'}")

# Save a lightweight dataset summary
dataset_summary = {
    "dataset_handle": DATASET_HANDLE,
    "dataset_root": str(dataset_root.resolve()),
    "train_dir": str(train_dir.resolve()),
    "test_dir": str(test_dir.resolve()) if test_dir else None,
    "train_image_count": count_images_in_directory(train_dir),
    "test_image_count": count_images_in_directory(test_dir) if test_dir else None,
}
with open(ARTIFACTS_DIR / "dataset_summary.json", "w", encoding="utf-8") as f:
    json.dump(dataset_summary, f, indent=2)

# Build datasets
if test_dir and test_dir.exists():
    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        validation_split=VAL_SPLIT,
        subset="training",
        seed=SEED,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        validation_split=VAL_SPLIT,
        subset="validation",
        seed=SEED,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
    )

    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        shuffle=False,
        seed=SEED,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
    )
else:
    # Fallback: if no separate test dir exists, split the train dir into train/val only
    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        validation_split=VAL_SPLIT,
        subset="training",
        seed=SEED,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        validation_split=VAL_SPLIT,
        subset="validation",
        seed=SEED,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
    )

    test_ds = val_ds

class_names = train_ds.class_names
num_classes = len(class_names)

print(f"Classes detected: {class_names}")

with open(ARTIFACTS_DIR / "label_mapping.json", "w", encoding="utf-8") as f:
    json.dump({idx: name for idx, name in enumerate(class_names)}, f, indent=2)

# Performance optimizations
train_ds = train_ds.cache().shuffle(1000, seed=SEED).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)
test_ds = test_ds.prefetch(buffer_size=AUTOTUNE)

# -----------------------------
# Model building
# -----------------------------
data_augmentation = tf.keras.Sequential(
    [
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.1),
        tf.keras.layers.RandomZoom(0.1),
    ],
    name="data_augmentation",
)

base_model = tf.keras.applications.MobileNetV2(
    input_shape=IMG_SIZE + (3,),
    include_top=False,
    weights="imagenet",
)
base_model.trainable = False

inputs = tf.keras.Input(shape=IMG_SIZE + (3,))
x = data_augmentation(inputs)
x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
x = base_model(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.3)(x)
outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

model = tf.keras.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

model.summary()

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(ARTIFACTS_DIR / "best_model.keras"),
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1,
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=3,
        restore_best_weights=True,
        verbose=1,
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.2,
        patience=2,
        verbose=1,
    ),
]

# -----------------------------
# Initial training
# -----------------------------
print("\nStarting initial training...")
history_1 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=INITIAL_EPOCHS,
    callbacks=callbacks,
)

# -----------------------------
# Fine-tuning
# -----------------------------
print("\nStarting fine-tuning...")
base_model.trainable = True

# Freeze earlier layers, fine-tune later layers only
fine_tune_at = int(len(base_model.layers) * 0.7)
for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=FINE_TUNE_LR),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

history_2 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=INITIAL_EPOCHS + FINE_TUNE_EPOCHS,
    initial_epoch=history_1.epoch[-1] + 1,
    callbacks=callbacks,
)

# Load best saved model before evaluation
model = tf.keras.models.load_model(ARTIFACTS_DIR / "best_model.keras")

# -----------------------------
# Evaluation
# -----------------------------
print("\nEvaluating model...")
test_loss, test_accuracy = model.evaluate(test_ds, verbose=1)

metrics_summary = {
    "test_loss": float(test_loss),
    "test_accuracy": float(test_accuracy),
    "num_classes": num_classes,
    "class_names": class_names,
}

with open(ARTIFACTS_DIR / "metrics_summary.json", "w", encoding="utf-8") as f:
    json.dump(metrics_summary, f, indent=2)

print(f"\nTest Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy:.4f}")

# Collect true labels and predictions
y_true = []
for _, labels in test_ds:
    y_true.extend(labels.numpy())
y_true = np.array(y_true)

y_prob = model.predict(test_ds, verbose=1)
y_pred = np.argmax(y_prob, axis=1)

# Save evaluation artifacts
save_classification_report(
    y_true=y_true,
    y_pred=y_pred,
    class_names=class_names,
    output_path=ARTIFACTS_DIR / "classification_report.txt",
)

cm = confusion_matrix(y_true, y_pred)
plot_confusion_matrix(
    cm=cm,
    class_names=class_names,
    output_path=ARTIFACTS_DIR / "confusion_matrix.png",
)

plot_training_history(
    history_1=history_1,
    history_2=history_2,
    output_path=ARTIFACTS_DIR / "training_history.png",
)

plot_sample_predictions(
    model=model,
    dataset=test_ds,
    class_names=class_names,
    output_path=ARTIFACTS_DIR / "sample_predictions.png",
)

print("\nAll done.")
print(f"Artifacts saved in: {ARTIFACTS_DIR.resolve()}")