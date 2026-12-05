
import os, cv2
import numpy as np
from CNNClassifier.CNNClassifier import CNNClassifier

IMGS_DIR = "test_imgs"

CLASSES = ["rock", "paper", "scissors"]

classifier = CNNClassifier()

for cls in CLASSES:
    print("-" * 20, cls, "-" * 20)
    cls_path = os.path.join(IMGS_DIR, cls)
    for filename in filter(lambda filename: filename.endswith(".png"), os.listdir(cls_path)):
        img_path = os.path.join(cls_path, filename)
        prediction = classifier.predict_path(img_path)
        print(prediction)

