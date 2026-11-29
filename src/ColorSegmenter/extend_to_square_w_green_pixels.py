
import cv2, os
import numpy as np

BASE_DIR = os.path.join("CNNClassifier", "datasets", "kaggle_drgfreeman")
INPUT_DIR = os.path.join(BASE_DIR, "scissors")
OUTPUT_DIR = os.path.join(BASE_DIR, "scissors_square")

for img_path in filter(lambda file_path: file_path.endswith(".png"), os.listdir(INPUT_DIR)):

    img = cv2.imread(os.path.join(INPUT_DIR, img_path))
    blurred_img = cv2.GaussianBlur(img, (5, 5), 0)

    hsv_img = cv2.cvtColor(blurred_img, cv2.COLOR_BGR2HSV)
    low_green = np.array([40, 0, 0])
    high_green = np.array([75, 255, 255])
    mask = cv2.inRange(hsv_img, low_green, high_green)
    
    green_pixels = img[mask == 255] # green_pixels.shape (N, 3)
    median_green = tuple(int(v) for v in np.median(green_pixels, axis=0))
    img_height, img_width, _ = img.shape
    stripe_height = (img_width - img_height) // 2
    green_stripe = np.full((stripe_height, img_width, 3), median_green, dtype=np.uint8)
    square_img = np.concat([green_stripe, img, green_stripe], axis=0)
    
    # a hatarvonal meg eles, GaussianBlur pedig az egesz kepet homalyossa tenne, ezert blending kell
    blend_height = 20  # number of pixels over which to blend (must be <= stripe_height)

    # --- Blend the seam at the bottom of the top stripe ---
    for i in range(blend_height):
        alpha = i / blend_height          # 0.0 (full stripe) → 1.0 (full original)
        row = stripe_height + i           # row index in result
        square_img[row] = (
            (1 - alpha) * green_stripe[0].astype(np.float32) +
            alpha       * img[i].astype(np.float32)
        ).astype(np.uint8)

    # --- Blend the seam at the top of the bottom stripe ---
    for i in range(blend_height):
        alpha = i / blend_height          # 0.0 (full original) → 1.0 (full stripe)
        row = stripe_height + img.shape[0] - blend_height + i   # row index in result
        square_img[row] = (
            (1 - alpha) * img[img.shape[0] - blend_height + i].astype(np.float32) +
            alpha       * green_stripe[0].astype(np.float32)
        ).astype(np.uint8)

    cv2.imwrite(os.path.join(OUTPUT_DIR, img_path), square_img)

