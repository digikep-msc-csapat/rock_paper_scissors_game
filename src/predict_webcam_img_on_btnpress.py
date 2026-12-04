
import cv2
import numpy as np
from Webcam.Webcam import square_crop, Webcam
from CNNClassifier.CNNClassifier import CNNClassifier

webcam = Webcam()
classifier = CNNClassifier()

cv2.namedWindow("webcam stream")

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
        prediction = classifier.predict_BGR_ndarray(square_frame)
        print(prediction)

cv2.destroyAllWindows()
