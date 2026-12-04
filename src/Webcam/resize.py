
import cv2, os

DST_SIZE = (512, 512)

BASE_PATH = os.path.join("WebcamReader", "saved_images", "Vivi_sotetbarna_pled_mesterseges_feny")
INPUT_PATH = os.path.join(BASE_PATH, "all1")
OUTPUT_PATH = os.path.join(BASE_PATH, "all1_512x512")
os.makedirs(OUTPUT_PATH, exist_ok=True)

for img_path in os.listdir(INPUT_PATH):
    if not img_path.endswith(".png"):
        continue
    original_img = cv2.imread(os.path.join(INPUT_PATH, img_path))
    resized_img = cv2.resize(original_img, DST_SIZE, interpolation=cv2.INTER_LANCZOS4)
    cv2.imwrite(os.path.join(OUTPUT_PATH, img_path), resized_img)
    
"""
# resize test -> 64x64, 128x128, 256x256, 512x512

BASE_PATH = os.path.join("WebcamReader", "saved_images", "resize_test")
INPUT_PATH = os.path.join(BASE_PATH, "input")
OUTPUT_PATH = os.path.join(BASE_PATH, "output")
DST_SIZE_POSTFIX_TUPLES = (
    ((64, 64), "64x64"),
    ((128, 128), "128x128"),
    ((256, 256), "256x256"),
    ((512, 512), "512x512")
)

for dst_size, dst_postfix in DST_SIZE_POSTFIX_TUPLES:
    for img_path in os.listdir(INPUT_PATH):
        original_img = cv2.imread(os.path.join(INPUT_PATH, img_path))
        resized_img = cv2.resize(original_img, dst_size, interpolation=cv2.INTER_LANCZOS4)
        name, ext = os.path.splitext(img_path)
        cv2.imwrite(os.path.join(OUTPUT_PATH, f"{name}_{dst_postfix}{ext}"), resized_img)
"""