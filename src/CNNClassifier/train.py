
import os
import numpy as np
from matplotlib import pyplot as plt
import pandas as pd

import torch
from torch.utils.data import Dataset, DataLoader

import torchvision.transforms.v2 as transforms
from torchvision.io import decode_image, ImageReadMode, write_png


# ----------------------------------------------
# 1.  DATASET PATHS & LABEL MAPPING
# ----------------------------------------------
# All datasets follow this structure:
#
#   dataset_name/
#       rock/       *.png
#       paper/      *.png
#       scissors/   *.png

DATASETS_DIR = os.path.join("CNNClassifier", "datasets")


# 1. split
"""
DATASET_NAMES_TRAIN = [
    'Lorant_feher_fal_vegyes_feny',
    'Lorant_vilagos_fa_termeszetes_feny',
    'Lorant_szurkeslilas_szonyeg_vegyes_feny',
    'Mihaly_vilagoszold_fal_vegyes_feny',
    'Vivi_narancs_fal_mesterseges_feny',
    'Vivi_sotetbarna_pled_mesterseges_feny',
    'kaggle_alexandre_donciu-julin'
]
DATASET_NAMES_VAL = [
    'mama_viragos_fal1_mesterseges_feny',
    'mama_viragos_fal2_mesterseges_feny'
]
DATASET_NAMES_TEST = [
    'kaggle_drgfreeman',
    'kaggle_roman_glushko_glu_train',
    'kaggle_roman_glushko_glu_val',
    'kaggle_roman_glushko_nasmi'
]
"""


# 2. split

DATASET_NAMES_TRAIN = [
    'Lorant_feher_fal_vegyes_feny',
    'Lorant_vilagos_fa_termeszetes_feny',
    'Vivi_narancs_fal_mesterseges_feny',
    'Vivi_sotetbarna_pled_mesterseges_feny',
    'mama_viragos_fal1_mesterseges_feny',
    'mama_viragos_fal2_mesterseges_feny',
    'kaggle_alexandre_donciu-julin'
]
DATASET_NAMES_VAL = [
    'Lorant_szurkeslilas_szonyeg_vegyes_feny'
]
DATASET_NAMES_TEST = [
    'Mihaly_vilagoszold_fal_vegyes_feny'
]


# split for testing purposes only
"""
DATASET_NAMES_TRAIN = [
    'kaggle_alexandre_donciu-julin'
]
DATASET_NAMES_VAL = [
    'kaggle_roman_glushko_glu_val'
]
DATASET_NAMES_TEST = [
    'kaggle_roman_glushko_nasmi'
]
"""

DATASET_NAMES = DATASET_NAMES_TRAIN + DATASET_NAMES_VAL + DATASET_NAMES_TEST
DATASET_DIRS = [os.path.join(DATASETS_DIR, dataset_dir) for dataset_dir in DATASET_NAMES]

CLASSES = ["rock", "paper", "scissors"]
LABEL_TO_CLS = {0: "rock", 1: "paper", 2: "scissors"}
CLS_TO_LABEL = {v: k for k, v in LABEL_TO_CLS.items()}


# ----------------------------------------------
# 2.  GET CLASS BALANCED SUBSET OF EACH DATASET
# ----------------------------------------------

def get_cls_to_img_paths(dataset_dir: str) -> dict[str, list[str]]:
    # Get img_paths for each class
    return {
        cls: [
            os.path.join(dataset_dir, cls, filename) for filename in filter(lambda filename: filename.endswith(".png"), os.listdir(os.path.join(dataset_dir, cls)))
        ] for cls in CLASSES
    }


SEED = 1234

def class_balanced_subset(cls_to_img_paths: dict[str, list[str]], seed: int = SEED,) -> dict[str, list[str]]:
    """
    Calculate min_class_count and randomly choose this many samples from each class.
    """

    min_class_count = min(len(img_paths) for img_paths in cls_to_img_paths.values())

    # Shuffle samples for each class
    rng = np.random.default_rng(seed)
    for cls in CLASSES:
        rng.shuffle(cls_to_img_paths[cls])

    # Take first min_class_count samples from each class
    return {
        cls: img_paths[:min_class_count] for cls, img_paths in cls_to_img_paths.items()
    }


dataset_name_to_cls_to_img_paths: dict[str, dict[str, list[str]]] = {
    dataset_name: get_cls_to_img_paths(dataset_dir) for dataset_name, dataset_dir in zip(DATASET_NAMES, DATASET_DIRS)
}    

for dataset_name, cls_to_img_paths in dataset_name_to_cls_to_img_paths.items():
    total = sum(len(img_paths) for img_paths in cls_to_img_paths.values())
    print(f"{dataset_name}: {total:,} images")
    for cls, img_paths in cls_to_img_paths.items():
        print(f"  {cls:>10}: {len(img_paths):,}")

    balanced_cls_to_img_paths = class_balanced_subset(cls_to_img_paths)
    balanced_total = sum(len(img_paths) for img_paths in balanced_cls_to_img_paths.values())
    print(f"balanced {dataset_name}: {balanced_total:,} images")
    for cls, img_paths in balanced_cls_to_img_paths.items():
        print(f"  {cls:>10}: {len(img_paths):,}")
    print('\n')
    dataset_name_to_cls_to_img_paths[dataset_name] = balanced_cls_to_img_paths


# ----------------------------------------------
# 3.  RPSDataset + Create Train, Val, Test splits
# ----------------------------------------------

class RPSDataset(Dataset):
    """
    Lightweight Rock-Paper-Scissors dataset.

    Stores only a list of (img_path, label) tuples; images are loaded
    lazily from disk on each __getitem__ call.

    Args:
        samples:   list of (image_path, integer_label) tuples.
        transform: optional torchvision transform applied to each PIL image.
    """

    def __init__(self, samples: list[tuple[str, int]], transform: transforms.Compose):
        self.samples   = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        img = decode_image(img_path, mode=ImageReadMode.RGB)
        if self.transform:
            img = self.transform(img)
        return img, label


train_samples, val_samples, test_samples = [], [], []
for split_samples, split_dataset_names in zip((train_samples, val_samples, test_samples), (DATASET_NAMES_TRAIN, DATASET_NAMES_VAL, DATASET_NAMES_TEST)):
    for dataset_name in split_dataset_names:
        for cls, img_paths in dataset_name_to_cls_to_img_paths[dataset_name].items():
            split_samples.extend((img_path, CLS_TO_LABEL[cls]) for img_path in img_paths)


n_all_samples = sum(len(samples) for samples in (train_samples, val_samples, test_samples))
for split_name, split_samples in zip(("train", "val", "test"), (train_samples, val_samples, test_samples)):
    print(f"{split_name}: {len(split_samples):,} images (ratio: {(len(split_samples) / n_all_samples):.2f})")
    for cls in CLASSES:
        print(f"  {cls:>10}: {sum(1 for _, label in split_samples if label == CLS_TO_LABEL[cls]):,}")


# ----------------------------------------------
# 4.  TRANSFORMS
# ----------------------------------------------

CNN_INPUT_SIZE = (128, 128)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

imagenet_mean_255 = tuple(int(channel_mean * 255) for channel_mean in IMAGENET_MEAN)

resize = transforms.Resize(CNN_INPUT_SIZE, interpolation='lanczos', antialias=True)
augmentations = [
    # color augmentations
    transforms.ColorJitter(
        brightness=0.4,
        contrast=0.4,
        saturation=0.3,
        hue=0.1
    ),
    transforms.RandomGrayscale(p=0.1),
    # spatial augmentations
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomAffine(
        degrees=20,
        translate=(0.1, 0.1),
        scale=(0.85, 1.15),
        fill=imagenet_mean_255
    ),
    # noise
    transforms.GaussianNoise(mean=0.0, sigma=0.02)
]
float32_normalize = [
    transforms.ToDtype(torch.float32, scale=True),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
]

resize_trafo = transforms.Compose([resize])
resize_augment_trafo = transforms.Compose([resize] + augmentations)
train_trafo = transforms.Compose([resize] + augmentations + float32_normalize)
eval_trafo = transforms.Compose([resize] + float32_normalize)


train_ds = RPSDataset(train_samples, train_trafo)
val_ds = RPSDataset(val_samples, eval_trafo)
test_ds = RPSDataset(test_samples, eval_trafo)


# ----------------------------------------------
# 5.  BEFORE / AFTER AUGMENTATION PREVIEW
# ----------------------------------------------

def create_before_after_augmentation_imgs(samples: list[tuple[str, int]], base_trafo: transforms.Compose, augment_trafo: transforms.Compose, output_dir: str, seed: int = SEED):
    rng = np.random.default_rng(seed)
    rng.shuffle(samples)
    cls_to_img_paths = {
        cls: [img_path for img_path, label in samples if LABEL_TO_CLS[label] == cls][:10] for cls in CLASSES
    }
    for cls, img_paths in cls_to_img_paths.items():
        imgs = [decode_image(img_path, mode=ImageReadMode.RGB) for img_path in img_paths]
        before_imgs = [base_trafo(img) for img in imgs]
        after_imgs = [augment_trafo(img) for img in imgs]
        before_img = np.concat([img.permute(1, 2, 0).numpy() for img in before_imgs], axis=1)
        after_img = np.concat([img.permute(1, 2, 0).numpy() for img in after_imgs], axis=1)
        before_after_img = np.concat([before_img, after_img], axis=0)
        write_png(torch.from_numpy(before_after_img).permute(2, 0, 1).contiguous(), os.path.join(output_dir, f"{cls}.png"))


BEFORE_AFTER_AUGMENTATION_IMGS_DIR = os.path.join('CNNClassifier', 'before_after_augmentation_imgs')
create_before_after_augmentation_imgs(samples=train_samples, base_trafo=resize_trafo, augment_trafo=resize_augment_trafo, output_dir=BEFORE_AFTER_AUGMENTATION_IMGS_DIR)

# ----------------------------------------------
# 6.  DATALOADERS
# ----------------------------------------------

BATCH_SIZE  = 32
NUM_WORKERS = os.cpu_count() // 2 # linux
# NUM_WORKERS = 0 # keep at 0 for MPS/macOS stability
print('num workers:', NUM_WORKERS)


train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=NUM_WORKERS)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

print(f"\nDataLoader batch size : {BATCH_SIZE}")
print(f"Train batches         : {len(train_loader):,}")
print(f"Val   batches         : {len(val_loader):,}")
print(f"Test  batches         : {len(test_loader):,}")



# ----------------------------------------------
# 7.  IMPORT CNN MODEL, PRINT SUMMARY
# ----------------------------------------------

from CNNClassifier.CNN import CNN
import torch.nn as nn

from torchinfo import summary

model = CNN()
summary(
    model,
    input_size=(1, 3, *CNN_INPUT_SIZE),
    col_names=["input_size", "output_size", "num_params", "kernel_size"],
)


# ----------------------------------------------
# 8.  TRAINING & EVALUATION UTILITIES
# ----------------------------------------------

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
    hours, remainder = divmod(elapsed, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{int(hours):02}:{int(minutes):02}:{int(seconds):02}"


def calc_results(
    mode: Literal["train", "val", "test"],
    total_loss: float,
    num_batches: int,
    labels: list[int],
    preds: list[int]
) -> dict[str, list]:
    loss = total_loss / num_batches
    accuracy  = accuracy_score(labels, preds)
    results = {
        f"{mode}_loss": [loss],
        f"{mode}_accuracy": [accuracy]
    }

    if mode != "train":
        recall    = recall_score(labels, preds, average="macro", zero_division=0)
        precision = precision_score(labels, preds, average="macro", zero_division=0)
        f1        = f1_score(labels, preds, average="macro", zero_division=0)
        results[f"{mode}_recall"] = [recall]
        results[f"{mode}_precision"] = [precision]
        results[f"{mode}_f1"] = [f1]

    return results


def merge_results(all_results: dict[str, list], new_results: dict[str, list]):
    for metric, values in new_results.items():
        all_results[metric].extend(values)


def print_latest_results(results: dict[str, list]):
    for metric, values in results.items():
        latest_value = values[-1]
        if isinstance(latest_value, float):
            latest_value = f"{latest_value:.4f}"
        print(f"{metric:<15}: {latest_value}")


def save_results(results: dict[str, list], output_path: str):
    pd.DataFrame(results).to_csv(output_path, index=False)
    print(f"Results saved to {output_path}")


def plot_learning_curves(results: dict[str, list], output_path: str):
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

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    print(f"Learning curves saved to {output_path}")


def plot_confusion_matrix(labels: list[int], preds: list[int], label_to_cls: dict[int, str], output_path: str):
    cm    = confusion_matrix(labels, preds)
    clses = [label_to_cls[i] for i in sorted(label_to_cls)]
    disp  = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=clses)
    disp.plot(cmap=plt.cm.Blues, values_format="d")
    plt.xticks(rotation=45, ha="right")
    plt.title("Confusion Matrix - Test Set")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    print(f"Confusion matrix saved to {output_path}")


def save_model(model: nn.Module, output_path: str):
    torch.save(model.state_dict(), output_path)
    print(f"Model checkpoint saved to {output_path}")


def load_model(model: nn.Module, device: str, model_checkpoint_path: str):
    model.load_state_dict(torch.load(model_checkpoint_path, map_location=device))


def eval_model(
    model:       nn.Module,
    dataloader:  DataLoader,
    loss_fn,
    device:      str
):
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

    return total_loss, len(dataloader), all_labels, all_preds


def train_epoch(
    model:          nn.Module,
    dataloader:     DataLoader,
    optimizer,
    loss_fn,
    device:         str
):
    model.train()
    all_preds:  list[int] = []
    all_labels: list[int] = []
    total_loss = 0.0

    for images, labels in dataloader:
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

    return total_loss, len(dataloader), all_labels, all_preds


class EarlyStopping:
    """
    Stops training if val_accuracy doesn't improve for patience epochs.
    Saves model checkpoint for the best val_accuracy model.
    """
    def __init__(self, patience: int, output_path: str):
        self.max_val_accuracy = 0.0
        self.n_epochs_wout_improvement = 0
        self.patience = patience
        self.output_path = output_path


    def step(self, model: nn.Module, val_accuracy: float) -> bool:
        """
        returns true if training should stop
        """
        if val_accuracy > self.max_val_accuracy:
            self.max_val_accuracy = val_accuracy
            self.n_epochs_wout_improvement = 0
            save_model(model, self.output_path)
        else:
            self.n_epochs_wout_improvement += 1

        return self.n_epochs_wout_improvement >= self.patience


# ----------------------------------------------
# 9. START TRAINING
# ----------------------------------------------

EPOCHS       = 10
PATIENCE     = 5
LEARNING_RATE = 1e-4
DROPOUT_RATE  = 0.4
WEIGHT_DECAY = 2e-4

RESULTS_DIR = os.path.join("CNNClassifier", "results")
MODELS_DIR = os.path.join("CNNClassifier", "models")
for dir in (RESULTS_DIR, MODELS_DIR):
    os.makedirs(dir, exist_ok=True)

RESULTS_TRAIN_VAL_PATH = os.path.join(RESULTS_DIR, "results_train_val.csv")
RESULTS_TEST_PATH = os.path.join(RESULTS_DIR, "results_test.csv")
LEARNING_CURVES_PATH = os.path.join(RESULTS_DIR, "learning_curves.png")
CONFUSION_MATRIX_PATH = os.path.join(RESULTS_DIR, "confusion_matrix.png")
MODEL_CHECKPOINT_EPOCH_PATH = os.path.join(MODELS_DIR, "model_checkpoint_epoch_{}.pth")
MODEL_CHECKPOINT_BEST_PATH = os.path.join(MODELS_DIR, "model_checkpoint_best.pth")

device = (
    "mps"  if torch.backends.mps.is_available() else
    "cuda" if torch.cuda.is_available()          else
    "cpu"
)
print(f"\nUsing device: {device}")

set_seed(SEED)

model     = CNN(dropout_rate=DROPOUT_RATE).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
loss_fn   = nn.CrossEntropyLoss()
stopper   = EarlyStopping(PATIENCE, MODEL_CHECKPOINT_BEST_PATH)

# init all_results_train_val dict
all_results_train_val = {}
all_results_train_val["epoch"] = []
for mode in ("train", "val"):
    all_results_train_val[f"{mode}_loss"] = []
    all_results_train_val[f"{mode}_accuracy"] = []
    if mode != "train":
        all_results_train_val[f"{mode}_recall"] = []
        all_results_train_val[f"{mode}_precision"] = []
        all_results_train_val[f"{mode}_f1"] = []
all_results_train_val["elapsed_time"] = []

start_time = time.time()

for epoch in range(1, EPOCHS + 1):

    train_total_loss, train_num_batches, train_labels, train_preds = train_epoch(model, train_loader, optimizer, loss_fn, device)
    val_total_loss, val_num_batches, val_labels, val_preds = eval_model(model, val_loader, loss_fn, device)
    scheduler.step()
    
    epoch_results_train = calc_results("train", train_total_loss, train_num_batches, train_labels, train_preds)
    epoch_results_val = calc_results("val", val_total_loss, val_num_batches, val_labels, val_preds)

    all_results_train_val["epoch"].append(epoch)
    merge_results(all_results_train_val, epoch_results_train)
    merge_results(all_results_train_val, epoch_results_val)
    all_results_train_val["elapsed_time"].append(format_elapsed_time(start_time))

    print_latest_results(all_results_train_val)
    save_results(all_results_train_val, RESULTS_TRAIN_VAL_PATH)
    plot_learning_curves(all_results_train_val, LEARNING_CURVES_PATH)
    save_model(model, MODEL_CHECKPOINT_EPOCH_PATH.format(f"{epoch:02}"))

    should_stop = stopper.step(model, all_results_train_val["val_accuracy"][-1])
    if should_stop:
        break



# ----------------------------------------------
# 10. EVALUATE BEST MODEL CHECKPOINT ON TEST SET
# ----------------------------------------------

load_model(model, device, MODEL_CHECKPOINT_BEST_PATH)

test_total_loss, test_num_batches, test_labels, test_preds = eval_model(model, test_loader, loss_fn, device)

results_test = calc_results("test", test_total_loss, test_num_batches, test_labels, test_preds)

print_latest_results(results_test)
save_results(results_test, RESULTS_TEST_PATH)
plot_confusion_matrix(test_labels, test_preds, LABEL_TO_CLS, CONFUSION_MATRIX_PATH)

