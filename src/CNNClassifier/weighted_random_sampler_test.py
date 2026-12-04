
import os, math

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler


DATASETS_DIR = os.path.join("CNNClassifier", "datasets")
AUGMENTED_DATASETS_DIR = os.path.join("CNNClassifier", "datasets", "augmented")

DATASET_NAMES_ORIGINAL = [
    "__Lorant__feher_fal_vegyes_feny",
    "__Lorant__szurkeslilas_szonyeg_vegyes_feny",
    "__Lorant__vilagos_fa_termeszetes_feny",
    "__Vivi__narancs_fal_mesterseges_feny",
    "__Vivi__sotetbarna_pled_mesterseges_feny",
    "__mama__viragos_fal1_mesterseges_feny",
    "__mama__viragos_fal2_mesterseges_feny",
    "__Mihaly__vilagoszold_fal_vegyes_feny",
    "kaggle__alexandre_donciu-julin__"
]
DATASET_DIRS_ORIGINAL = [os.path.join(DATASETS_DIR, dataset_name) for dataset_name in DATASET_NAMES_ORIGINAL]

DATASET_NAMES_AUGMENTED = [
    "__Vivi__narancs_fal_mesterseges_feny",
    "__Vivi__sotetbarna_pled_mesterseges_feny",
    "__mama__viragos_fal1_mesterseges_feny",
    "__mama__viragos_fal2_mesterseges_feny",
    "__Mihaly__vilagoszold_fal_vegyes_feny",
    "kaggle__alexandre_donciu-julin__"
]
DATASET_DIRS_AUGMENTED = [os.path.join(AUGMENTED_DATASETS_DIR, dataset_name) for dataset_name in DATASET_NAMES_AUGMENTED]

# a tanito halmazra hasznalom csak a WeightedRandomSampler-t, igy csak az original kepeket kell nezni
# DATASET_DIRS = DATASET_DIRS_ORIGINAL + DATASET_DIRS_AUGMENTED
DATASET_DIRS = DATASET_DIRS_ORIGINAL


CLASSES = ["rock", "paper", "scissors"]
LABEL_TO_CLS = {0: "rock", 1: "paper", 2: "scissors"}
CLS_TO_LABEL = {v: k for k, v in LABEL_TO_CLS.items()}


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


all_samples = []
for dataset_dir in DATASET_DIRS:
    all_samples.extend(get_samples(dataset_dir))


PEOPLE = [
    "__Lorant__",
    "__Vivi__",
    "__mama__",
    "__Mihaly__",
    "__alexandre_donciu-julin__"
]


def get_person(img_path: str, people: list[str] = PEOPLE) -> str | None:
    for person in people:
        if person in img_path:
            return person

# convert from (img_path, label) to (person, label)
all_samples = [(get_person(img_path), label) for img_path, label in all_samples]


class PersonLabelDataset(Dataset):
    """
    Stores a list of (person, label) tuples.
    """

    def __init__(self, samples: list[tuple[str, int]]):
        self.samples   = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[str, int]:
        return self.samples[idx]



def make_weighted_random_sampler(dataset: PersonLabelDataset):
    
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


train_ds = PersonLabelDataset(all_samples)
sampler = make_weighted_random_sampler(train_ds)
train_loader = DataLoader(
    train_ds,
    batch_size=32,
    sampler=sampler,
    shuffle=False,
    num_workers=0
)


# -------------------------
# RUN TRAIN
# -------------------------

# original counts

person_to_count_original, label_to_count_original = {}, {}
for person, label in train_ds.samples:
    person_to_count_original[person] = person_to_count_original.get(person, 0) + 1
    label_to_count_original[label] = label_to_count_original.get(label, 0) + 1

total_count_original = len(train_ds)

assert total_count_original == sum(count for count in person_to_count_original.values())
assert total_count_original == sum(count for count in label_to_count_original.values())


# balanced counts

EPOCHS = 100

person_to_count_balanced, label_to_count_balanced = {}, {}

for epoch in range(EPOCHS):
    for people, labels in train_loader:
        for person, label in zip(people, labels.tolist()):
            person_to_count_balanced[person] = person_to_count_balanced.get(person, 0) + 1
            label_to_count_balanced[label] = label_to_count_balanced.get(label, 0) + 1

total_count_balanced = EPOCHS * len(train_ds)

assert total_count_balanced == sum(count for count in person_to_count_balanced.values())
assert total_count_balanced == sum(count for count in label_to_count_balanced.values())


# comparison original vs balanced counts

print("people ratios original:")
for person, count in person_to_count_original.items():
    print(f"{person:<10}: {count / total_count_original:.4f}")
print()

print("people ratios balanced:")
for person, count in person_to_count_balanced.items():
    print(f"{person:<10}: {count / total_count_balanced:.4f}")
print()

print("label ratios original:")
for label, count in label_to_count_original.items():
    print(f"{label:<10}: {count / total_count_original:.4f}")
print()

print("label ratios balanced:")
for label, count in label_to_count_balanced.items():
    print(f"{label:<10}: {count / total_count_balanced:.4f}")
