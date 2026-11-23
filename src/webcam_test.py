
import cv2
import os

# Windows alatt DirectShow, más rendszereken automatikus backend
if os.name == "nt":
	backend = cv2.CAP_DSHOW
else:
	backend = cv2.CAP_ANY

for index in range(10):

	print(f"\n[INFO] Kamera vizsgálata: {index}")

	camera = cv2.VideoCapture(index, backend)

	if not camera.isOpened():
		camera.release()
		continue

	ret, frame = camera.read()

	if ret:
		print(f"[SUCCESS] Működő kamera! Index: {index}")

		cv2.imshow(f"Kamera index: {index}", frame)

		print("Nyomj meg egy billentyűt a következő kamerához.")
		print("Q = kilépés")

		key = cv2.waitKey(0) & 0xFF

		camera.release()
		cv2.destroyAllWindows()

		if key == ord('q'):
			break

	else:
		print(f"[WARNING] Kamera {index}: nem olvasható kép.")
		camera.release()

cv2.destroyAllWindows()

print("\n[INFO] Vizsgálat befejezve.")
