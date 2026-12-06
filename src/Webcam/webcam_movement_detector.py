
import cv2
import numpy as np
import time
import os
from pathlib import Path
from collections import deque
from datetime import datetime


# ==========================================
# BEÁLLÍTHATÓ PARAMÉTEREK
# ==========================================

CAMERA_INDEX = 0

FPS = 10
N = 5
EPSILON = 10.0

SAVE_DIRECTORY = os.path.join("Webcam", "saved_images")


# ==========================================
# KAMERA ELINDÍTÁSA
# ==========================================

def open_camera(camera_index=0):

	if os.name == "nt":
		backends = [
			cv2.CAP_DSHOW,
			cv2.CAP_MSMF,
			cv2.CAP_ANY
		]

	elif os.name == "posix" and os.uname().sysname == "Darwin":
		backends = [
			cv2.CAP_AVFOUNDATION,
			cv2.CAP_ANY
		]

	else:
		backends = [
			cv2.CAP_V4L2,
			cv2.CAP_ANY
		]

	for backend in backends:
		try:
			camera = cv2.VideoCapture(camera_index, backend)

			if camera.isOpened():
				print("[INFO] Kamera sikeresen elindult.")
				return camera

			camera.release()

		except Exception as e:
			print(f"[WARNING] Kamera backend hiba: {e}")

	raise RuntimeError("Nem sikerült elindítani a webkamerát!")


# ==========================================
# KÉPKOCKÁK ÖSSZEHASONLÍTÁSA
# ==========================================

def calculate_difference(frame1, frame2):

	gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
	gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

	difference = cv2.absdiff(gray1, gray2)

	return float(np.mean(difference))


# ==========================================
# KÉP MENTÉSE
# ==========================================

def save_photo(frame):

	Path(SAVE_DIRECTORY).mkdir(parents=True, exist_ok=True)

	timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")

	filename = Path(SAVE_DIRECTORY) / f"photo_{timestamp}.jpg"

	success = cv2.imwrite(str(filename), frame)

	if success:
		print(f"[SUCCESS] Sikeres fényképmentés: {filename}")
		return True

	print("[ERROR] Nem sikerült elmenteni a képet!")
	return False


# ==========================================
# FŐ PROGRAM
# ==========================================

def main():

	if FPS <= 0 or N < 2 or EPSILON < 0:
		print("[ERROR] Érvénytelen beállítások!")
		return

	camera = None
	window_name = "Webcam - Mozgaserzekeles"

	try:

		camera = open_camera(CAMERA_INDEX)
		ret, frame = camera.read()

		frames = deque(maxlen=N)

		interval = 1.0 / FPS
		last_sample_time = 0.0

		photo_saved = False

		cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

		print("[INFO] Mozgásfigyelés elindult.")
		print("[INFO] ESC vagy Q: kilépés")

		while True:

			ret, frame = camera.read()

			if not ret:
				print("[WARNING] Nem sikerült képkockát olvasni.")
				frames.clear()
				photo_saved = False
				time.sleep(0.1)
				continue
				
			current_time = time.monotonic()

			# FPS szerinti mintavételezés
			if current_time - last_sample_time >= interval:

				last_sample_time = current_time

				frames.append(frame.copy())

				if len(frames) == N:

					differences = []

					for i in range(1, len(frames)):
						diff = calculate_difference(
							frames[i - 1],
							frames[i]
						)

						differences.append(diff)

					is_stable = all(
						diff <= EPSILON for diff in differences
					)

					if is_stable:

						if not photo_saved:
							if save_photo(frames[-1]):
								photo_saved = True

					else:
						photo_saved = False

			# Webkamera élőképének megjelenítése
			display_frame = frame.copy()

			if len(frames) == N:
				if photo_saved:
					status = "PHOTO SAVED"
					color = (0, 255, 0)
				else:
					status = "MONITORING"
					color = (0, 165, 255)
			else:
				status = "WAITING FOR FRAMES"
				color = (255, 255, 0)

			cv2.putText(
				display_frame,
				status,
				(20, 35),
				cv2.FONT_HERSHEY_SIMPLEX,
				0.8,
				color,
				2
			)

			cv2.imshow(window_name, display_frame)

			# Kilépés ESC vagy Q billentyűvel
			key = cv2.waitKey(1) & 0xFF

			if key == 27 or key == ord('q'):
				break

			# Ablak bezárásának ellenőrzése
			if cv2.getWindowProperty(
				window_name,
				cv2.WND_PROP_VISIBLE
			) < 1:
				break

	except KeyboardInterrupt:
		print("\n[INFO] Program leállítása...")

	except Exception as e:
		print(f"[ERROR] {type(e).__name__}: {e}")

	finally:

		if camera is not None:
			pass
			# camera.release()

		cv2.destroyAllWindows()

		print("[INFO] Kamera felszabadítva.")


if __name__ == "__main__":
	main()
