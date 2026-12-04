
"""
n samples for each person:
* Lorant: 17,793 images
* Vivi: 7,338 images
* mama: 2,994 images
* Mihaly: 8,020 images
* kaggle_alexandre_donciu-julin: 2,010 images

Goal: create a more person balanced (less person biased) validation/test dataset by doubling every person's except Lorant's images with offline spatial data augmentation.
Train dataset's person and class imbalances will be handled with WeightedRandomSampler.
"""

import os
import torchvision.transforms.v2 as transforms
from torchvision.io import decode_image, ImageReadMode, write_png


INPUT_BASE_DIR = os.path.join("CNNClassifier", "datasets")
OUTPUT_BASE_DIR = os.path.join("CNNClassifier", "datasets", "augmented")

DATASET_NAMES = [
    "__Vivi__narancs_fal_mesterseges_feny",
    "__Vivi__sotetbarna_pled_mesterseges_feny",
    "__mama__viragos_fal1_mesterseges_feny",
    "__mama__viragos_fal2_mesterseges_feny",
    "__Mihaly__vilagoszold_fal_vegyes_feny",
    "kaggle__alexandre_donciu-julin__"
]

CLASSES = ["rock", "paper", "scissors"]

def augment_img(input_path: str, output_path: str, augment_trafo: transforms.Compose):
    img = decode_image(input_path, mode=ImageReadMode.RGB)
    write_png(augment_trafo(img), output_path)


IMAGENET_MEAN = (0.485, 0.456, 0.406)
imagenet_mean_255 = tuple(int(channel_mean * 255) for channel_mean in IMAGENET_MEAN)

# spatial augmentations only
augmentations = [
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomAffine(
        degrees=20,
        translate=(0.1, 0.1),
        scale=(0.85, 1.15),
        fill=imagenet_mean_255
    )
]

augment_trafo = transforms.Compose(augmentations)

for dataset_name in DATASET_NAMES:
    for cls in CLASSES:
        input_dir = os.path.join(INPUT_BASE_DIR, dataset_name, cls)
        output_dir = os.path.join(OUTPUT_BASE_DIR, dataset_name, cls)
        os.makedirs(output_dir, exist_ok=True)
        for filename in filter(lambda filename: filename.endswith(".png"), os.listdir(input_dir)):
            augment_img(
                os.path.join(input_dir, filename),
                os.path.join(output_dir, filename),
                augment_trafo
            )

        