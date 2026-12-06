
import cv2, os
from Webcam.webcam import square_crop, Webcam

saved_img_idx = 0
SAVE_DIR = os.path.join("WebcamReader", "saved_images")
DELAY_IN_MS = 100

webcam = Webcam()

cv2.namedWindow("webcam stream")

while True:

    frame = webcam.read()

    square_frame = square_crop(frame)

    cv2.imshow("webcam stream", square_frame)

    k = cv2.waitKey(DELAY_IN_MS)
    if k%256 == 27: # ESC
        break

    cv2.imwrite(os.path.join(SAVE_DIR, f"{saved_img_idx:04}.png"), square_frame)
    saved_img_idx += 1

cv2.destroyAllWindows()
