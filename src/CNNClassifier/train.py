
import os, math
import numpy as np
from matplotlib import pyplot as plt
import pandas as pd

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.optim.lr_scheduler import SequentialLR, LinearLR, CosineAnnealingLR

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


TRAIN_DATASET_NAMES = [
    "__Lorant__feher_fal_vegyes_feny",
    "__Lorant__vilagos_fa_termeszetes_feny",
    "__Vivi__sotetbarna_pled_mesterseges_feny",
    "__mama__viragos_fal1_mesterseges_feny",
    "kaggle__alexandre_donciu-julin__"
]
VAL_DATASET_NAMES = [
    "__Lorant__szurkeslilas_szonyeg_vegyes_feny",
    "__Vivi__narancs_fal_mesterseges_feny",
    os.path.join("augmented", "__Vivi__narancs_fal_mesterseges_feny"),
    "__mama__viragos_fal2_mesterseges_feny",
    os.path.join("augmented", "__mama__viragos_fal2_mesterseges_feny")
]
TEST_DATASET_NAMES = [
    "__Mihaly__vilagoszold_fal_vegyes_feny",
    # os.path.join("augmented", "__Mihaly__vilagoszold_fal_vegyes_feny")
]


# split for testing purposes only
"""
TRAIN_DATASET_NAMES = [
    'kaggle__alexandre_donciu-julin__'
]
VAL_DATASET_NAMES = [
    os.path.join("unused", 'kaggle_roman_glushko_glu_val')
]
TEST_DATASET_NAMES = [
    os.path.join("unused", 'kaggle_roman_glushko_nasmi')
]
"""

TRAIN_DATASET_DIRS = [os.path.join(DATASETS_DIR, dataset_name) for dataset_name in TRAIN_DATASET_NAMES]
VAL_DATASET_DIRS = [os.path.join(DATASETS_DIR, dataset_name) for dataset_name in VAL_DATASET_NAMES]
TEST_DATASET_DIRS = [os.path.join(DATASETS_DIR, dataset_name) for dataset_name in TEST_DATASET_NAMES]


CLASSES = ["rock", "paper", "scissors"]
LABELS = [i for i in range(len(CLASSES))]
CLS_TO_LABEL = {cls: label for cls, label in zip(CLASSES, LABELS)}
LABEL_TO_CLS = {label: cls for cls, label in zip(CLASSES, LABELS)}


# ----------------------------------------------
# 2.  GET SAMPLES
# ----------------------------------------------

def get_samples(dataset_dir: str) -> tuple[str, int]:
    """
    get samples in the form: (img_path, label)
    """
    samples = []
    for cls in CLASSES:
        cls_dir = os.path.join(dataset_dir, cls)
        for filename in filter(lambda filename: filename.endswith(".png"), os.listdir(cls_dir)):
            samples.append((os.path.join(cls_dir, filename), CLS_TO_LABEL[cls]))
    return samples


SEED = 1234

def class_balanced_subset(samples: list[tuple[str, int]], seed: int = SEED,) -> list[tuple[str, int]]:
    """
    Calculate min_class_count and randomly choose this many samples from each class.
    """

    class_counts = [
        sum(1 for _, label in samples if label == label_) for label_ in LABELS
    ]
    min_class_count = min(class_counts)

    # Shuffle samples and take first min_class_count samples from each class
    rng = np.random.default_rng(seed)

    samples_balanced = []
    for label in LABELS:
        samples_label = list(filter(lambda img_path_label: img_path_label[1] == label, samples))
        rng.shuffle(samples_label)
        samples_balanced.extend(samples_label[:min_class_count])
    
    return samples_balanced



def print_dataset_name_samples(dataset_name: str, dataset_samples: list[tuple[str, int]]):
    print(f"{dataset_name}: {len(dataset_samples):,} images")
    for label in LABELS:
        print(f"\t{LABEL_TO_CLS[label]:>10}: {sum(1 for _, label_ in dataset_samples if label_ == label):,}")
    print()



train_samples, val_samples, test_samples = [], [], []
for split_name, split_dataset_names, split_dataset_dirs, split_samples in zip(
    ("train", "val", "test"),
    (TRAIN_DATASET_NAMES, VAL_DATASET_NAMES, TEST_DATASET_NAMES),
    (TRAIN_DATASET_DIRS, VAL_DATASET_DIRS, TEST_DATASET_DIRS),
    (train_samples, val_samples, test_samples)
):
    print("-" * 20, split_name, "-" * 20)
    
    for dataset_name, dataset_dir in zip(split_dataset_names, split_dataset_dirs):
        dataset_samples = get_samples(dataset_dir)
        print_dataset_name_samples(dataset_name, dataset_samples)

        if split_name != "train":
            dataset_samples = class_balanced_subset(dataset_samples)
            print_dataset_name_samples(f"balanced {dataset_name}", dataset_samples)

        split_samples.extend(dataset_samples)

    print_dataset_name_samples(f"{split_name} total", split_samples)



n_all_samples = sum(len(samples) for samples in (train_samples, val_samples, test_samples))
for split_name, split_samples in zip(("train", "val", "test"), (train_samples, val_samples, test_samples)):
    print(f"{split_name}: {len(split_samples):,} images (ratio: {(len(split_samples) / n_all_samples):.2f})")


# ----------------------------------------------
# 3.  RPSDataset + WeightedRandomSampler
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


# WeightedRandomSampler for train set only

PEOPLE = [
    "__Lorant__",
    "__Vivi__",
    "__mama__",
    "__Mihaly__",
    "__alexandre_donciu-julin__"
]

def get_person(img_path: str, people: list[str] = PEOPLE) -> str:
    for person in people:
        if person in img_path:
            return person
    raise ValueError(f'Image path "{img_path}" contains no person.')


def make_weighted_random_sampler(dataset: RPSDataset):
    person_to_count = {}
    for person, _ in dataset.samples:
        person_to_count[person] = person_to_count.get(person, 0) + 1

    weights = [1 / math.sqrt(person_to_count[person]) for person, _ in dataset.samples]

    label_to_weight = {}
    for (_, label), weight in zip(dataset.samples, weights):
        label_to_weight[label] = label_to_weight.get(label, 0) + weight

    weights = [(1 / label_to_weight[label]) * weight for (_, label), weight in zip(dataset.samples, weights)]

    return WeightedRandomSampler(
        weights=weights,
        num_samples=len(weights),
        replacement=True
    )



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
    transforms.RandomErasing(
        p=0.2,
        scale=(0.02, 0.15),
        ratio=(0.3, 3.0),
        value=imagenet_mean_255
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


# ----------------------------------------------
# 5.  BEFORE / AFTER AUGMENTATION PREVIEW
# ----------------------------------------------

def numpy_to_tensor(img: np.ndarray):
    return torch.from_numpy(img).permute(2, 0, 1).contiguous()


def tensor_to_numpy(img: torch.Tensor):
    return img.permute(1, 2, 0).numpy()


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
        before_img = np.concat([tensor_to_numpy(img) for img in before_imgs], axis=1)
        after_img = np.concat([tensor_to_numpy(img) for img in after_imgs], axis=1)
        before_after_img = np.concat([before_img, after_img], axis=0)
        write_png(numpy_to_tensor(before_after_img), os.path.join(output_dir, f"{cls}.png"))


BEFORE_AFTER_AUGMENTATION_IMGS_DIR = os.path.join('CNNClassifier', 'before_after_augmentation_imgs')
create_before_after_augmentation_imgs(samples=train_samples, base_trafo=resize_trafo, augment_trafo=resize_augment_trafo, output_dir=BEFORE_AFTER_AUGMENTATION_IMGS_DIR)

# ----------------------------------------------
# 6.  DATALOADERS
# ----------------------------------------------

train_ds = RPSDataset(train_samples, train_trafo)
val_ds = RPSDataset(val_samples, eval_trafo)
test_ds = RPSDataset(test_samples, eval_trafo)

sampler = make_weighted_random_sampler(train_ds)

BATCH_SIZE  = 32
NUM_WORKERS = os.cpu_count() // 2 # linux
# NUM_WORKERS = 0 # keep at 0 for MPS/macOS stability
print('num workers:', NUM_WORKERS)

train_loader = DataLoader(
    train_ds,
    batch_size=BATCH_SIZE,
    sampler=sampler,
    shuffle=False,
    num_workers=NUM_WORKERS
)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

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

EPOCHS       = 20
WARMUP       = 4
PATIENCE     = 7
LEARN_RATE = 1e-4
DROPOUT_RATE  = 0.5
WEIGHT_DECAY = 3e-4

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
optimizer = torch.optim.Adam(model.parameters(), lr=LEARN_RATE, weight_decay=WEIGHT_DECAY)
warmup_scheduler = LinearLR(optimizer, start_factor=0.2, end_factor=1.0, total_iters=WARMUP)
cosine_scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS-WARMUP)
scheduler = SequentialLR(optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[WARMUP])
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

