
import cv2
import numpy as np
from Webcam import square_crop, Webcam

webcam = Webcam()

cv2.namedWindow("webcam stream")

saved_img_idx = 0

while True:

    frame = webcam.read()
    
    # vegyuk a frame-bol csak a kozepso, negyzetes reszt
    square_frame = square_crop(frame)

    # cv2.imshow("webcam stream", square_frame)
    cv2.imshow("webcam stream", square_frame)

    k = cv2.waitKey(1)
    if k%256 == 27: # ESC
        break
    if k%256 == 32: # space
        # cv2.imwrite(f"WebcamReader/saved_images/{saved_img_idx:02}.png", square_frame)
        # cv2.imwrite(f"WebcamReader/saved_images/{saved_img_idx:02}.png", frame)
        print("image saved")
        saved_img_idx += 1

cv2.destroyAllWindows()
