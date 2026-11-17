
import cv2
from PIL import Image

from CNNClassifier.predict import CNNClassifier

model = CNNClassifier()

webcam = cv2.VideoCapture(0)

cv2.namedWindow("webcam stream")

while True:

    ret, frame = webcam.read()
    if not ret:
        print("could not read frame")
        break

    # vegyuk a frame-bol csak a kozepso, negyzetes reszt
    height, width, _ = frame.shape
    y_start = (width-height)//2
    y_end = -y_start
    square_frame = frame[:,y_start:y_end,:]

    cv2.imshow("webcam stream", square_frame)

    k = cv2.waitKey(1)
    if k%256 == 27: # ESC
        break
    if k%256 == 32: # space
        cv2.imwrite("WebcamReader/tmp/tmp.png", square_frame)
        image = Image.open("WebcamReader/tmp/tmp.png").convert("RGB")
        print(model.predict(image))


webcam.release()

cv2.destroyAllWindows()

