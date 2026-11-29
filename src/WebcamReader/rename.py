
import os

DIR_PATH = os.path.join("WebcamReader", "saved_images", "kaggle_roman_glushko_glu", "val", "scissors")

filenames = os.listdir(DIR_PATH)
for filename in filenames:
    if not filename.endswith(".png"):
            continue
    name, ext = os.path.splitext(filename)
    os.rename(os.path.join(DIR_PATH, filename), os.path.join(DIR_PATH, f"{name}_{ext}"))
