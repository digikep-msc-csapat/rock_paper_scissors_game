
import os
import numpy as np

import torch
import torchvision.transforms.v2 as transforms

from CNNClassifier.CNN import CNN


LABEL_TO_CLS: dict[int, str] = {0: "rock", 1: "paper", 2: "scissors"}
CLS_TO_LABEL: dict[str, int] = {v: k for k, v in LABEL_TO_CLS.items()}

CNN_INPUT_SIZE = (128, 128)
DROPOUT_RATE = 0.3

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

resize_trafo = transforms.Resize(CNN_INPUT_SIZE, interpolation='lanczos', antialias=True)
float32_normalize_trafos = [
    transforms.ToDtype(torch.float32, scale=True),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
]
eval_trafo = transforms.Compose([resize_trafo] + float32_normalize_trafos)

device = (
    "mps"  if torch.backends.mps.is_available() else
    "cuda" if torch.cuda.is_available()         else
    "cpu"
)
print(f"\nUsing device: {device}")


class CNNClassifier:

    def __init__(self, model_checkpoint_path: str = os.path.join('CNNClassifier', 'models', 'trained_cnn.pth'), min_confidence: float = 0.7, device: str = device):
        self.model = CNN(dropout_rate=DROPOUT_RATE)
        self.model.load_state_dict(torch.load(model_checkpoint_path, map_location=device))
        self.model.to(device)
        self.model.eval()
        
        self.trafo = eval_trafo
        self.min_confidence = min_confidence


    def predict(self, img: torch.Tensor):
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

