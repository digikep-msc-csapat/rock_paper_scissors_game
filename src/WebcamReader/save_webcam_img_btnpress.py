
import cv2

webcam = cv2.VideoCapture(0)

cv2.namedWindow("webcam stream")

saved_img_idx = 0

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
    print(frame.shape)

    k = cv2.waitKey(1)
    if k%256 == 27: # ESC
        break
    if k%256 == 32: # space
        # cv2.imwrite(f"WebcamReader/saved_images/{saved_img_idx:02}.png", square_frame)
        cv2.imwrite(f"WebcamReader/saved_images/{saved_img_idx:02}.png", frame)
        print("image saved")
        saved_img_idx += 1

webcam.release()

cv2.destroyAllWindows()
