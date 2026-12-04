
import cv2
import numpy as np

CAMERA_IDX = 0


def square_crop(img: np.ndarray):
    height, width, _ = img.shape    
    diff = abs(height - width)
    cut1 = cut2 = diff // 2
    if diff % 2 != 0:
        cut1 += 1
    x_start, x_end, y_start, y_end = 0, height, 0, width
    shorter_side = min(height, width)
    if height > shorter_side:
        x_start += cut1
        x_end -= cut2
    if width > shorter_side:
        y_start += cut1
        y_end -= cut2
    square_img = img[x_start:x_end,y_start:y_end,:]
    new_height, new_width, _ = square_img.shape
    # print("square img shape:", new_height, new_width)
    assert new_height == new_width
    return square_img


class Webcam:

    def __init__(self, camera_idx: int = CAMERA_IDX):
        self.webcam = cv2.VideoCapture(camera_idx)


    def read(self) -> np.ndarray:
        ret, frame = self.webcam.read()
        if not ret:
            raise RuntimeError("could not read frame")
        return frame


    def __del__(self):
        self.webcam.release()
        print("webcam released")



