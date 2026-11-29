
import cv2, os
import numpy as np

IMGS_DIR = os.path.join("CNNClassifier", "datasets", "kaggle_drgfreeman", "paper")

cv2.namedWindow("img")

for img_path in filter(lambda file_path: file_path.endswith(".png"), os.listdir(IMGS_DIR)):

    img = cv2.imread(os.path.join(IMGS_DIR, img_path))
    cv2.imshow("img", img)
    cv2.waitKey(0)

    blurred_img = cv2.GaussianBlur(img, (5, 5), 0)
    cv2.imshow("img", blurred_img)
    cv2.waitKey(0)

    hsv_img = cv2.cvtColor(blurred_img, cv2.COLOR_BGR2HSV)
    low_green = np.array([40, 0, 0])
    high_green = np.array([75, 255, 255])
    mask = cv2.inRange(hsv_img, low_green, high_green)
    cv2.imshow("img", mask)
    cv2.waitKey(0)

    green_pixels = img[mask == 255] # green_pixels.shape (N, 3)
    median_green = tuple(int(v) for v in np.median(green_pixels, axis=0))
    img_height, img_width, _ = img.shape
    stripe_height = (img_width - img_height) // 2
    green_stripe = np.full((stripe_height, img_width, 3), median_green, dtype=np.uint8)
    square_img = np.concat([green_stripe, img, green_stripe], axis=0)
    cv2.imshow("img", square_img)
    cv2.waitKey(0)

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

    cv2.imshow("img", square_img)
    cv2.waitKey(0)

    cv2.destroyAllWindows()

