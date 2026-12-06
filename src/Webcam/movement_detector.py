
import cv2
import numpy as np
from collections import deque
import time

FPS = 10
N = 5
EPSILON = 10.0


class MovementDetector:
    """
    Parameters
    ----------
    fps     : frame sampling rate (frames/s)
    n       : number of consecutive frames required to calculate motion/stability
    epsilon : maximum mean-pixel difference between adjacent frames that
                still counts as "not moving"
    """

    def __init__(self, fps: float = FPS, n: int = N, epsilon: float = EPSILON):
        self.fps     = fps
        self.n       = n
        self.epsilon = epsilon

        self.frames = deque(maxlen=n)
        self._last_sample_time: float = 0.0
        self._is_stable: bool = False   # state from the previous evaluation


    def calculate_difference(self, frame1, frame2):

        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

        difference = cv2.absdiff(gray1, gray2)

        return float(np.mean(difference))



    def is_next_stable_frame(self, frame) -> bool:
        """
        Feed the next camera frame and return True when switching from moving to stable.
        """

        current_time = time.monotonic()

        if current_time - self._last_sample_time < 1.0 / self.fps:
            # Not yet time for the next sample; keep the previous verdict
            return False

        self._last_sample_time = current_time
        self.frames.append(frame.copy())

        if len(self.frames) < self.n:
            return False  # still warming up

        differences = [
            self.calculate_difference(self.frames[i - 1], self.frames[i])
            for i in range(1, len(self.frames))
        ]
        is_stable = all(diff <= self.epsilon for diff in differences)

        if is_stable and not self._is_stable:
            # Rising edge: was moving, now stable
            self._is_stable = True
            return True

        if not is_stable:
            self._is_stable = False

        return False


