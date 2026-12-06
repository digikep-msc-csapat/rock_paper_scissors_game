from __future__ import annotations

import cv2
import numpy as np


MIN_BOUNDING_BOX_TO_FRAME_RATIO = 0.05
CROP_SIDE_TO_FRAME_HEIGHT_RATIO = 1.1

# fill value for pixels outside the frame
IMAGENET_MEAN = (0.485, 0.456, 0.406)
imagenet_mean_255 = tuple(int(channel_mean * 255) for channel_mean in IMAGENET_MEAN)
imagenet_mean_255_bgr = (imagenet_mean_255[2], imagenet_mean_255[1], imagenet_mean_255[0])


class HandSegmenter:
    """Segments hands from a BGR frame using HSV colour thresholding.

    Pipeline
    --------
    1. BGR → HSV
    2. cv2.inRange with the supplied lower/upper HSV bounds  → binary mask
    3. Morphology: erode → dilate → dilate → erode           → clean mask
    4. Find the two largest contours in the mask
    5. For each contour, compute an extended square bounding box and crop

    Parameters
    ----------
    lower    : HSV lower bound, shape (3,), dtype uint8
    upper    : HSV upper bound, shape (3,), dtype uint8
    min_side : minimum pixel side length for returned crops (default 100)
    """

    def __init__(
        self,
        lower: np.ndarray,
        upper: np.ndarray,
        min_bounding_box_to_frame_ratio: float = MIN_BOUNDING_BOX_TO_FRAME_RATIO,
        crop_side_to_frame_height_ratio: float = CROP_SIDE_TO_FRAME_HEIGHT_RATIO,
        fill_value: tuple[int, int, int] = imagenet_mean_255_bgr
    ):
        self.lower = lower.astype(np.uint8)
        self.upper = upper.astype(np.uint8)
        self.min_bounding_box_to_frame_ratio = min_bounding_box_to_frame_ratio
        self.crop_side_to_frame_height_ratio = crop_side_to_frame_height_ratio
        self.fill_value = fill_value

        # Fixed 5×5 structuring element for morphological ops
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    # ------------------------------------------------------------------
    # Public methods
    # ------------------------------------------------------------------

    def convert_HSV_to_opencv_values(self, HSV_value: np.ndarray) -> np.ndarray:
        HSV_value_converted = HSV_value.copy()
        HSV_value_converted[0] = HSV_value_converted[0] // 2
        HSV_value_converted[1] = int(HSV_value_converted[1] * (255 / 100))
        HSV_value_converted[2] = int(HSV_value_converted[2] * (255 / 100))
        return HSV_value_converted


    def segment(self, frame: np.ndarray) -> np.ndarray:
        """Return a binary mask of skin-coloured regions.

        Parameters
        ----------
        frame : BGR image (H × W × 3, uint8)

        Returns
        -------
        mask : uint8 binary image (255 = foreground, 0 = background)
        """
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        raw_mask = cv2.inRange(
            hsv,
            self.convert_HSV_to_opencv_values(self.lower),
            self.convert_HSV_to_opencv_values(self.upper)
        )

        # erode → dilate → dilate → erode
        k = self._kernel
        mask = cv2.erode(raw_mask, k, iterations=1)
        mask = cv2.dilate(mask, k, iterations=2)
        mask = cv2.erode(mask, k, iterations=1)

        return mask


    # crop with fill
    def extend_to_square(
        self, img: np.ndarray, center: tuple[int, int], n: int, fill_value
    ) -> np.ndarray:
        h, w, c = img.shape
        cx, cy = center

        # Compute top-left and bottom-right of the desired crop in image coordinates
        half = n // 2
        x1, y1 = cx - half, cy - half
        x2, y2 = x1 + n, y1 + n  # Using x1 + n guarantees exact (n, n) output

        # Create output canvas pre-filled with custom value (e.g., imagenet_mean)
        crop = np.full((n, n, c), fill_value, dtype=img.dtype)

        # Compute intersection with valid image bounds
        src_x1, src_y1 = max(0, x1), max(0, y1)
        src_x2, src_y2 = min(w, x2), min(h, y2)

        # Only copy if the crop overlaps with the image at all
        if src_x1 < src_x2 and src_y1 < src_y2:
            dst_x1 = src_x1 - x1
            dst_x2 = dst_x1 + (src_x2 - src_x1)
            dst_y1 = src_y1 - y1
            dst_y2 = dst_y1 + (src_y2 - src_y1)

            crop[dst_y1:dst_y2, dst_x1:dst_x2] = img[src_y1:src_y2, src_x1:src_x2].copy()

        return crop, (src_x1, src_y1, src_x2, src_y2)
    

    def extract_hand_crops(
        self,
        frame: np.ndarray,
        mask: np.ndarray,
    ) -> list[tuple[np.ndarray, tuple[int, int, int, int]]]:
        """Find up to two hand crops in *frame* guided by *mask*.

        Each bounding box is checked if it reaches self.min_bounding_box_to_frame_ratio.
        If not, discard that bounding box.
        
        Remaining bounding boxes are sorted descending by size.
        We keep just the 2 largest bounding boxes.
        They are then sorted by center_x ascending (x is opencv x-axis, not numpy x-axis)
        
        Each crop is extended to a square with a side of frame_height * self.crop_side_to_frame_height_ratio.
        Pixels which would fall outside of the frame are filled with self.fill_value pixels.
        
        Parameters
        ----------
        frame : original BGR image
        mask  : binary mask returned by :meth:`segment`

        Returns
        -------
        List of up to 2 items, each ``(crop_bgr, (x1, y1, x2, y2))``,
        sorted left-to-right by the x-centre of the bounding box.
        ``x1,y1,x2,y2`` are the extended-square coordinates in *frame* space.
        """
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            return []

        # Keep the two largest contours by area
        sorted_contours = sorted(contours, key=cv2.contourArea, reverse=True)
        top_contours = sorted_contours[:2]

        results: list[tuple[np.ndarray, tuple[int, int, int, int], int]] = []

        frame_h, frame_w, _ = frame.shape
        frame_area = frame_h * frame_w

        for cnt in top_contours:
            x, y, w, h = cv2.boundingRect(cnt)

            # skip tiny noise blobs
            bounding_box_area = w * h
            if bounding_box_area / frame_area < self.min_bounding_box_to_frame_ratio:
                continue

            cx, cy = x + w // 2, y + h // 2
            crop_side = int(frame_h * self.crop_side_to_frame_height_ratio)
            crop, (x1, y1, x2, y2) = self.extend_to_square(frame, (cx, cy), crop_side, self.fill_value)

            results.append((crop, (x1, y1, x2, y2), cx))

        # Sort left-to-right
        results.sort(key=lambda item: item[2])

        return [(crop, bbox) for crop, bbox, _ in results]

