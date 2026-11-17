import os
import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader

import torchvision.transforms as transforms


# ─────────────────────────────────────────────────────────────────────────────
# 1.  DATASET PATHS & LABEL MAPPING
# ─────────────────────────────────────────────────────────────────────────────
# Both datasets have been pre-downloaded and flattened to this structure:
#
#   kaggle_moroney_rps_dataset/
#       rock/       *.png
#       paper/      *.png
#       scissors/   *.png
#
#   kaggle_glushko_rps_dataset/
#       rock/       *.png
#       paper/      *.png
#       scissors/   *.png
#
# Paths are expressed relative to this script's own directory so the code
# works regardless of where the working directory is set at runtime.

_HERE = os.path.dirname(os.path.abspath(__file__))

DATASET_DIRS = [
    os.path.join(_HERE, "CNNClassifier/kaggle_moroney_rps_dataset"),
    os.path.join(_HERE, "CNNClassifier/kaggle_glushko_rps_dataset"),
]

LABEL_TO_CLS: dict[int, str] = {0: "rock", 1: "paper", 2: "scissors"}
CLS_TO_LABEL: dict[str, int] = {v: k for k, v in LABEL_TO_CLS.items()}


# ─────────────────────────────────────────────────────────────────────────────
# 2.  SCAN DATASET FOLDERS → flat list of (image_path, label) tuples
# ─────────────────────────────────────────────────────────────────────────────
# Each dataset root contains exactly three subdirectories named rock/, paper/,
# scissors/ with only .png images inside — no recursion needed.

def scan_dataset_folder(root: str) -> list[tuple[str, int]]:
    """
    Read all .png images from <root>/rock/, <root>/paper/, <root>/scissors/.
    Returns a list of (absolute_image_path, integer_label) tuples.
    """
    samples: list[tuple[str, int]] = []
    for cls, label in CLS_TO_LABEL.items():
        cls_dir = os.path.join(root, cls)
        for filename in os.listdir(cls_dir):
            if filename.lower().endswith(".png"):
                samples.append((os.path.join(cls_dir, filename), label))
    return samples


all_samples: list[tuple[str, int]] = []
for dataset_dir in DATASET_DIRS:
    dataset_samples = scan_dataset_folder(dataset_dir)
    dataset_name    = os.path.basename(dataset_dir)
    print(f"{dataset_name}: {len(dataset_samples):,} images")
    for label, cls in LABEL_TO_CLS.items():
        n = sum(1 for _, l in dataset_samples if l == label)
        print(f"  {cls:>10}: {n:,}")
    all_samples.extend(dataset_samples)

print(f"\nTotal: {len(all_samples):,} images")
for label, cls in LABEL_TO_CLS.items():
    n = sum(1 for _, l in all_samples if l == label)
    print(f"  {cls:>10}: {n:,}")


# ─────────────────────────────────────────────────────────────────────────────
# 3.  STRATIFIED SPLIT
#
#   • val  split: perfectly class-balanced (1:1:1 ratio)
#   • test split: perfectly class-balanced (1:1:1 ratio)
#   • train split: all remaining samples (may be slightly imbalanced;
#                  handled by weighted CrossEntropyLoss during training)
#
#   n_per_class_per_split = floor(val_test_ratio * minority_class_count)
#
#   Using the minority class size as the reference ensures the balanced
#   val/test sets are as large as possible without discarding any class.
# ─────────────────────────────────────────────────────────────────────────────

SEED = 42


def stratified_split(
    samples: list[tuple[str, int]],
    val_test_ratio: float = 0.10,
    seed: int = SEED,
) -> tuple[list, list, list]:
    """
    Split *samples* into train / val / test.

    Val and test are perfectly class-balanced:
        n_per_class_per_split = floor(val_test_ratio * minority_class_count)

    All remaining samples (after removing val + test) go to train.

    Returns (train_samples, val_samples, test_samples).
    """
    rng = np.random.default_rng(seed)

    # Group indices by class label
    class_indices: dict[int, list[int]] = {label: [] for label in LABEL_TO_CLS}
    for idx, (_, label) in enumerate(samples):
        class_indices[label].append(idx)

    # Shuffle each group independently for reproducibility
    for label in class_indices:
        rng.shuffle(class_indices[label])

    # Balanced val/test size is determined by the minority class
    min_class_count = min(len(idxs) for idxs in class_indices.values())
    n_per_class = int(min_class_count * val_test_ratio)

    if n_per_class == 0:
        raise ValueError(
            f"val_test_ratio={val_test_ratio} is too small: "
            f"minority class has only {min_class_count} samples."
        )

    train_indices: list[int] = []
    val_indices:   list[int] = []
    test_indices:  list[int] = []

    for label, idxs in class_indices.items():
        # First n_per_class → val, next n_per_class → test, rest → train
        val_indices.extend(idxs[:n_per_class])
        test_indices.extend(idxs[n_per_class: 2 * n_per_class])
        train_indices.extend(idxs[2 * n_per_class:])

    train_samples = [samples[i] for i in train_indices]
    val_samples   = [samples[i] for i in val_indices]
    test_samples  = [samples[i] for i in test_indices]

    return train_samples, val_samples, test_samples


train_samples, val_samples, test_samples = stratified_split(all_samples)

print(f"\nSplit sizes:")
print(f"  train: {len(train_samples):,}")
print(f"  val  : {len(val_samples):,}")
print(f"  test : {len(test_samples):,}")

print("\nPer-class counts in each split:")
for split_name, split in [("train", train_samples), ("val", val_samples), ("test", test_samples)]:
    counts = {cls: sum(1 for _, l in split if l == label) for label, cls in LABEL_TO_CLS.items()}
    print(f"  {split_name:>6}: {counts}")


# ─────────────────────────────────────────────────────────────────────────────
# 4.  RPSDataset
# ─────────────────────────────────────────────────────────────────────────────

class RPSDataset(Dataset):
    """
    Lightweight Rock-Paper-Scissors dataset.

    Stores only a list of (image_path, label) tuples; images are loaded
    lazily from disk on each __getitem__ call, so memory usage during
    splitting and setup is negligible.

    Args:
        samples:   list of (absolute_image_path, integer_label) tuples.
        transform: optional torchvision transform applied to each PIL image.
    """

    def __init__(self, samples: list[tuple[str, int]], transform=None):
        self.samples   = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


# Instantiate the three splits with a plain Resize + ToTensor transform for now.
# Proper normalisation transforms (with mean/std computed on the train split)
# will be assigned later, before training begins.
_base_trafo = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
])

train_ds = RPSDataset(train_samples, transform=_base_trafo)
val_ds   = RPSDataset(val_samples,   transform=_base_trafo)
test_ds  = RPSDataset(test_samples,  transform=_base_trafo)

print(f"\nRPSDataset sizes  →  train: {len(train_ds):,}  |  val: {len(val_ds):,}  |  test: {len(test_ds):,}")


# ─────────────────────────────────────────────────────────────────────────────
# 5.  PER-CHANNEL MEAN & STD  (computed on the train split only)
# ─────────────────────────────────────────────────────────────────────────────
# We compute statistics only on the train split to avoid any information
# leakage from the val/test splits into the normalisation parameters.
# The same train-split statistics are then used to normalise all three splits.

def compute_perchannel_mean_std(
    dataset: RPSDataset,
    batch_size: int = 256,
    num_workers: int = 0,
) -> tuple[list[float], list[float]]:
    """
    Compute per-channel mean and std over *dataset*.
    Assumes images are (C, H, W) float tensors in [0, 1].
    num_workers=0 is used by default because MPS/macOS can be unstable
    with multiprocessing in DataLoader; increase if running on Linux/CUDA.
    """
    loader = DataLoader(dataset, batch_size=batch_size,
                        shuffle=False, num_workers=num_workers)

    mean = torch.zeros(3)
    std  = torch.zeros(3)
    n_samples = 0

    for images, _ in loader:
        b = images.size(0)
        images = images.view(b, 3, -1)          # (B, C, H*W)
        mean += images.mean(dim=[0, 2]) * b
        std  += images.std(dim=[0, 2])  * b
        n_samples += b

    mean /= n_samples
    std  /= n_samples
    return mean.tolist(), std.tolist()


train_mean, train_std = compute_perchannel_mean_std(train_ds)
print(train_mean)
print(train_std)
print(f"\nTrain mean (per channel): {[f'{v:.4f}' for v in train_mean]}")
print(f"Train std  (per channel): {[f'{v:.4f}' for v in train_std]}")


# ─────────────────────────────────────────────────────────────────────────────
# 6.  TRANSFORMS
# ─────────────────────────────────────────────────────────────────────────────
# train transform: Resize → augmentation → ToTensor → Normalize
# val/test transform: Resize → ToTensor → Normalize  (no augmentation)
#
# Augmentations chosen for hand gesture images:
#   • ColorJitter     – lighting/colour invariance
#   • RandomAffine    – position, scale, rotation invariance
#   • RandomHorizontalFlip – a mirrored hand still shows the same gesture

def build_trafo(
    augment: bool,
    mean: list[float],
    std:  list[float],
) -> transforms.Compose:
    steps = [transforms.Resize((64, 64))]

    if augment:
        steps += [
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            transforms.RandomHorizontalFlip(p=0.3),
        ]

    steps += [
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ]

    return transforms.Compose(steps)


train_trafo = build_trafo(augment=True,  mean=train_mean, std=train_std)
val_trafo   = build_trafo(augment=False, mean=train_mean, std=train_std)
test_trafo  = build_trafo(augment=False, mean=train_mean, std=train_std)

# Assign the final transforms to each split dataset.
# Because each RPSDataset owns its transform independently there is no
# need for any deep-copy: simply set the attribute directly.
train_ds.transform = train_trafo
val_ds.transform   = val_trafo
test_ds.transform  = test_trafo


# ─────────────────────────────────────────────────────────────────────────────
# 7.  BEFORE / AFTER AUGMENTATION PREVIEW
# ─────────────────────────────────────────────────────────────────────────────
# For each class we randomly pick one image, open it twice, apply two
# different transforms (plain resize vs. full augmentation + normalisation),
# and show them side by side.
#
# Note: normalised tensors can have pixel values outside [0, 1], so we
# clamp before displaying to avoid matplotlib colour clipping warnings.

import matplotlib.pyplot as plt


def show_augmentation_preview(
    samples: list[tuple[str, int]],
    train_trafo: transforms.Compose,
    mean: list[float],
    std:  list[float],
    seed: int = SEED,
) -> None:
    rng = np.random.default_rng(seed)

    # A display-only transform: resize and convert to tensor, but do NOT
    # normalise, so pixel values stay in [0, 1] and colours look natural.
    display_trafo = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
    ])

    fig, axes = plt.subplots(
        nrows=len(LABEL_TO_CLS),
        ncols=2,
        figsize=(5, 3 * len(LABEL_TO_CLS)),
    )

    for row, (label, cls) in enumerate(LABEL_TO_CLS.items()):
        cls_samples = [(p, l) for p, l in samples if l == label]
        path, _ = cls_samples[int(rng.integers(len(cls_samples)))]
        image = Image.open(path).convert("RGB")

        before = display_trafo(image)                           # [0, 1] tensor

        # Augmentation transform includes Normalize, so we de-normalise for
        # display: pixel = (normalised_pixel * std) + mean
        after_normalised = train_trafo(image)
        std_t  = torch.tensor(std).view(3, 1, 1)
        mean_t = torch.tensor(mean).view(3, 1, 1)
        after  = (after_normalised * std_t + mean_t).clamp(0, 1)

        axes[row, 0].imshow(before.permute(1, 2, 0).numpy())
        axes[row, 0].set_title(f"{cls}  —  original")
        axes[row, 0].axis("off")

        axes[row, 1].imshow(after.permute(1, 2, 0).numpy())
        axes[row, 1].set_title(f"{cls}  —  augmented")
        axes[row, 1].axis("off")

    plt.suptitle("Before vs. After Augmentation (one sample per class)", y=1.01)
    plt.tight_layout()
    plt.show()


show_augmentation_preview(all_samples, train_trafo, train_mean, train_std)


# ─────────────────────────────────────────────────────────────────────────────
# 8.  CLASS WEIGHTS  (for weighted CrossEntropyLoss)
# ─────────────────────────────────────────────────────────────────────────────
# Weights are computed from train labels only.
# Formula used by sklearn 'balanced': w_c = n_total / (n_classes * n_c)

from sklearn.utils.class_weight import compute_class_weight

train_labels = [label for _, label in train_samples]

class_weights_np = compute_class_weight(
    class_weight="balanced",
    classes=np.array(sorted(LABEL_TO_CLS.keys())),
    y=np.array(train_labels),
)
class_weights = torch.tensor(class_weights_np, dtype=torch.float32)

print("\nClass weights for CrossEntropyLoss:")
for label, cls in LABEL_TO_CLS.items():
    print(f"  {cls:>10} (label {label}): {class_weights[label]:.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# 9.  DATALOADERS
# ─────────────────────────────────────────────────────────────────────────────

BATCH_SIZE  = 32
NUM_WORKERS = 0   # keep at 0 for MPS/macOS stability

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=NUM_WORKERS)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

print(f"\nDataLoader batch size : {BATCH_SIZE}")
print(f"Train batches         : {len(train_loader):,}")
print(f"Val   batches         : {len(val_loader):,}")
print(f"Test  batches         : {len(test_loader):,}")


# ─────────────────────────────────────────────────────────────────────────────
# 10.  CNN MODEL  —  RPS_CNN
# ─────────────────────────────────────────────────────────────────────────────
# Architecture for fixed 64×64 RGB input:
#
#   Input            (B,   3, 64, 64)
#   ── ConvBlock 1 ──────────────────────────────────────────────────────────
#   Conv2d(  3→ 32, k=5, pad=2)  BN  ReLU
#   Conv2d( 32→ 64, k=5, pad=2)  BN  ReLU
#   MaxPool2d(2)                               → (B,  64, 32, 32)
#   ── ConvBlock 2 ──────────────────────────────────────────────────────────
#   Conv2d( 64→128, k=5, pad=2)  BN  ReLU
#   Conv2d(128→256, k=5, pad=2)  BN  ReLU
#   MaxPool2d(2)                               → (B, 256, 16, 16)
#   ── Spatial compression ──────────────────────────────────────────────────
#   MaxPool2d(2)                               → (B, 256,  8,  8)
#   Flatten                                    → (B, 16384)
#   ── Classifier ───────────────────────────────────────────────────────────
#   Linear(16384 → 512)  BN1d  ReLU  Dropout(p)
#   Linear(  512 →   3)
#
# No AdaptiveAvgPool2d: the architecture is intentionally tied to 64×64 input.
# A 3rd MaxPool2d(2) replaces it, reducing 16×16 → 8×8 explicitly.

import torch.nn as nn

from CNNClassifier.RPSCNN import RPSCNN

# ─────────────────────────────────────────────────────────────────────────────
# 11.  MODEL SUMMARY
# ─────────────────────────────────────────────────────────────────────────────


from torchinfo import summary

_model_for_summary = RPSCNN()
summary(
    _model_for_summary,
    input_size=(1, 3, 64, 64),
    col_names=["input_size", "output_size", "num_params", "kernel_size"],
)


# ─────────────────────────────────────────────────────────────────────────────
# 12.  TRAINING & EVALUATION UTILITIES
# ─────────────────────────────────────────────────────────────────────────────

import time
from typing import Literal
from sklearn.metrics import (
    accuracy_score, recall_score, precision_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay,
)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    # torch.manual_seed covers MPS as well; cuda seed kept for portability
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def format_elapsed_time(start_time: float) -> str:
    elapsed = time.time() - start_time
    h, rem  = divmod(elapsed, 3600)
    m, s    = divmod(rem, 60)
    return f"{int(h):02}:{int(m):02}:{int(s):02}"


def eval_model(
    model:       nn.Module,
    dataloader:  DataLoader,
    loss_fn,
    device:      str,
    results:     dict[str, list],
    mode:        Literal["val", "test"],
    label_to_cls: dict[int, str] | None = None,
) -> None:
    if mode == "test" and label_to_cls is None:
        raise ValueError("label_to_cls must be provided for test mode")

    model.eval()
    all_preds:  list[int] = []
    all_labels: list[int] = []
    total_loss = 0.0

    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            total_loss += loss_fn(logits, labels).item()
            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)

    loss      = total_loss / len(dataloader)
    accuracy  = accuracy_score(all_labels, all_preds)
    recall    = recall_score(all_labels, all_preds, average="macro", zero_division=0)
    precision = precision_score(all_labels, all_preds, average="macro", zero_division=0)
    f1        = f1_score(all_labels, all_preds, average="macro", zero_division=0)

    print(f"  {mode}_loss     : {loss:.4f}")
    print(f"  {mode}_accuracy : {accuracy:.4f}")
    print(f"  {mode}_recall   : {recall:.4f}")
    print(f"  {mode}_precision: {precision:.4f}")
    print(f"  {mode}_f1       : {f1:.4f}")

    results[f"{mode}_loss"].append(loss)
    results[f"{mode}_accuracy"].append(accuracy)
    results[f"{mode}_recall"].append(recall)
    results[f"{mode}_precision"].append(precision)
    results[f"{mode}_f1"].append(f1)

    if mode == "test" and label_to_cls is not None:
        cm    = confusion_matrix(all_labels, all_preds)
        clses = [label_to_cls[i] for i in sorted(label_to_cls)]
        disp  = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=clses)
        disp.plot(cmap=plt.cm.Blues, values_format="d")
        plt.xticks(rotation=45, ha="right")
        plt.title("Confusion Matrix — Test Set")
        plt.tight_layout()
        plt.show()


def train_model(
    model:          nn.Module,
    train_loader:   DataLoader,
    val_loader:     DataLoader,
    optimizer,
    loss_fn,
    epochs:         int,
    device:         str,
    results:        dict[str, list],
) -> None:
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        all_preds:  list[int] = []
        all_labels: list[int] = []
        total_loss = 0.0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss   = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

        all_preds  = np.array(all_preds)
        all_labels = np.array(all_labels)

        train_loss     = total_loss / len(train_loader)
        train_accuracy = accuracy_score(all_labels, all_preds)

        print(f"\nEpoch {epoch}/{epochs}")
        print(f"  train_loss    : {train_loss:.4f}")
        print(f"  train_accuracy: {train_accuracy:.4f}")

        results["epoch"].append(epoch)
        results["train_loss"].append(train_loss)
        results["train_accuracy"].append(train_accuracy)

        val_results_tmp: dict[str, list] = {
            "val_loss": [], "val_accuracy": [], "val_recall": [],
            "val_precision": [], "val_f1": [],
        }
        eval_model(model, val_loader, loss_fn, device, val_results_tmp, "val")
        for key in val_results_tmp:
            results[key].append(val_results_tmp[key][0])

        elapsed = format_elapsed_time(start_time)
        print(f"  elapsed       : {elapsed}")
        results["elapsed_time"].append(elapsed)


# ─────────────────────────────────────────────────────────────────────────────
# 13.  LEARNING CURVE PLOT
# ─────────────────────────────────────────────────────────────────────────────

def plot_learning_curves(results: dict[str, list]) -> None:
    epochs = results["epoch"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(epochs, results["train_loss"], label="Train Loss",     color="steelblue")
    ax1.plot(epochs, results["val_loss"],   label="Val Loss",       color="tomato", linestyle="--")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Loss per Epoch")
    ax1.legend()
    ax1.grid(True)

    ax2.plot(epochs, results["train_accuracy"], label="Train Accuracy", color="steelblue")
    ax2.plot(epochs, results["val_accuracy"],   label="Val Accuracy",   color="tomato", linestyle="--")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Accuracy per Epoch")
    ax2.legend()
    ax2.grid(True)

    plt.suptitle("Learning Curves")
    plt.tight_layout()
    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# 14.  TRAINING RUN
# ─────────────────────────────────────────────────────────────────────────────

EPOCHS       = 20
LEARNING_RATE = 1e-3
DROPOUT_RATE  = 0.4

device = (
    "mps"  if torch.backends.mps.is_available() else
    "cuda" if torch.cuda.is_available()          else
    "cpu"
)
print(f"\nUsing device: {device}")

set_seed(SEED)

model     = RPSCNN(dropout_rate=DROPOUT_RATE).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
loss_fn   = nn.CrossEntropyLoss(weight=class_weights.to(device))

results_train: dict[str, list] = {
    "epoch":          [],
    "train_loss":     [],
    "train_accuracy": [],
    "val_loss":       [],
    "val_accuracy":   [],
    "val_recall":     [],
    "val_precision":  [],
    "val_f1":         [],
    "elapsed_time":   [],
}

train_model(model, train_loader, val_loader, optimizer, loss_fn, EPOCHS, device, results_train)


# ─────────────────────────────────────────────────────────────────────────────
# 15.  PLOT LEARNING CURVES
# ─────────────────────────────────────────────────────────────────────────────

plot_learning_curves(results_train)


# ─────────────────────────────────────────────────────────────────────────────
# 16.  TEST SET EVALUATION  +  CONFUSION MATRIX
# ─────────────────────────────────────────────────────────────────────────────

results_test: dict[str, list] = {
    "test_loss":      [],
    "test_accuracy":  [],
    "test_recall":    [],
    "test_precision": [],
    "test_f1":        [],
}

eval_model(model, test_loader, loss_fn, device, results_test, "test", LABEL_TO_CLS)


# ─────────────────────────────────────────────────────────────────────────────
# 17.  SAVE RESULTS & MODEL
# ─────────────────────────────────────────────────────────────────────────────

import pandas as pd

os.makedirs("results", exist_ok=True)
os.makedirs("models",  exist_ok=True)

pd.DataFrame(results_train).to_csv("results/results_train_rps_cnn.csv", index=False)
pd.DataFrame(results_test).to_csv("results/results_test_rps_cnn.csv",   index=False)
torch.save(model.state_dict(), "models/rps_cnn.pth")

print("\nResults saved to results/")
print("Model saved to models/rps_cnn.pth")
