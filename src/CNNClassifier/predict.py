
import os
import numpy as np
from PIL import Image

import torch

import torchvision.transforms as transforms

from RPSCNN import RPSCNN


LABEL_TO_CLS: dict[int, str] = {0: "rock", 1: "paper", 2: "scissors"}
CLS_TO_LABEL: dict[str, int] = {v: k for k, v in LABEL_TO_CLS.items()}


class CNNClassifier:

    TRAIN_MEAN = (0.6577635407447815, 0.6078075766563416, 0.6027921438217163)
    TRAIN_STD = (0.3386232554912567, 0.36589863896369934, 0.36310645937919617)

    def __init__(self, min_confidence: float = 0.7, trained_model_path: str = "models/rps_cnn.pth"):
        self.model = RPSCNN()
        self.model.load_state_dict(torch.load(trained_model_path))
        self.model.eval()
        
        self.trafo = transforms.Compose([
            transforms.Resize((64,64)),
            transforms.ToTensor(),
            transforms.Normalize(mean=self.TRAIN_MEAN, std=self.TRAIN_STD)
        ])

        self.min_confidence = min_confidence


    def predict(self, image):
        """
        returns a tuple, first item is the highest probability, second item is class name of highest probability label or uncertain if highest probability is lower than min_confifence
        """
        image = self.trafo(image)
        image = image.unsqueeze(0)          # (3,64,64) → (1,3,64,64)

        with torch.no_grad():
            logits = self.model(image)

        probs = torch.softmax(logits, dim=1)   # (1,3) — values sum to 1
        max_prob = probs.max().item()
        label = probs.argmax(dim=1).item()

        if max_prob >= self.min_confidence:
            return max_prob, LABEL_TO_CLS[label]
        else:
            return max_prob, f"uncertain - maybe {LABEL_TO_CLS[label]}?"


classifier = CNNClassifier()

image1 = Image.open("predict_images/glu_4.png").convert("RGB")
image2 = Image.open("predict_images/glu_13.png").convert("RGB")
image3 = Image.open("predict_images/scissors01-003.png").convert("RGB")

print(classifier.predict(image1))
print(classifier.predict(image2))
print(classifier.predict(image3))
