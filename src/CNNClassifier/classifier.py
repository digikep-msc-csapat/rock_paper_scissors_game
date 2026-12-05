
import os
import numpy as np
import cv2

import torch
import torchvision.transforms.v2 as transforms
from torchvision.io import decode_image, ImageReadMode

from CNNClassifier.CNN import CNN

MODEL_CHECKPOINT_PATH = os.path.join("CNNClassifier", "models", "train_run_04", "model_checkpoint_best.pth")

CLASSES = ["rock", "paper", "scissors"]
LABELS = [i for i in range(len(CLASSES))]
CLS_TO_LABEL = {cls: label for cls, label in zip(CLASSES, LABELS)}
LABEL_TO_CLS = {label: cls for cls, label in zip(CLASSES, LABELS)}


CNN_INPUT_SIZE = (128, 128)
DROPOUT_RATE = 0.4

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

resize = transforms.Resize(CNN_INPUT_SIZE, interpolation='lanczos', antialias=True)
float32_normalize = [
    transforms.ToDtype(torch.float32, scale=True),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
]
eval_trafo = transforms.Compose([resize] + float32_normalize)

device = (
    "mps"  if torch.backends.mps.is_available() else
    "cuda" if torch.cuda.is_available()         else
    "cpu"
)
print(f"\nUsing device: {device}")


def numpy_to_tensor(img: np.ndarray):
    return torch.from_numpy(img).permute(2, 0, 1).contiguous()


def tensor_to_numpy(img: torch.Tensor):
    return img.permute(1, 2, 0).numpy()



class CNNClassifier:

    def __init__(self, model_checkpoint_path: str = MODEL_CHECKPOINT_PATH, min_confidence: float = 0.7, device: str = device):
        self.model = CNN(dropout_rate=DROPOUT_RATE)
        self.model.load_state_dict(torch.load(model_checkpoint_path, map_location=device))
        self.model.eval()
        
        self.trafo = eval_trafo
        self.min_confidence = min_confidence


    def predict_path(self, img_path: str) -> tuple[float, str]:
        img = decode_image(img_path, mode=ImageReadMode.RGB)
        return self.predict_tensor(img)


    def predict_BGR_ndarray(self, img: np.ndarray) -> tuple[float, str]:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return self.predict_RGB_ndarray(img)


    def predict_RGB_ndarray(self, img: np.ndarray) -> tuple[float, str]:
        img = numpy_to_tensor(img)
        return self.predict_tensor(img)


    def predict_tensor(self, img: torch.Tensor) -> tuple[float, str]:
        """
        returns a tuple, first item is the highest probability, second item is class name of highest probability label
        """

        img = self.trafo(img)
        img = img.unsqueeze(0)          # (C,H,W) → (B,C,H,W)

        with torch.no_grad():
            logits = self.model(img)

        probs = torch.softmax(logits, dim=1)   # (1,3) — values sum to 1
        max_prob = probs.max().item()
        label = probs.argmax(dim=1).item()

        if max_prob >= self.min_confidence:
            return max_prob, LABEL_TO_CLS[label]
        else:
            return max_prob, f"uncertain - maybe {LABEL_TO_CLS[label]}?"

