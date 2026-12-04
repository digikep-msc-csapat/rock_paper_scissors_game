
import cv2, os

saved_img_idx = 0
SAVE_DIR = os.path.join("WebcamReader", "saved_images", "mama_viragos_fal_mesterseges_feny", "all2")
DELAY_IN_MS = 100

# Lorant feher fal, scissors meg nincs atnezve 694 utan !!!!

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

    # cv2.imshow("webcam stream", square_frame)
    cv2.imshow("webcam stream", square_frame)

    k = cv2.waitKey(DELAY_IN_MS)
    if k%256 == 27: # ESC
        break

    cv2.imwrite(os.path.join(SAVE_DIR, f"{saved_img_idx:04}.png"), square_frame)
    saved_img_idx += 1

webcam.release()

cv2.destroyAllWindows()
