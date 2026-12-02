"""Detect the dark, moving lower body of the near-side truck.

Call detect() on successive fresh frames while the robot is stationary.
The first frame is used to initialize the motion history.
"""
from collections import deque
from dataclasses import dataclass
import cv2
import numpy as np


@dataclass(frozen=True)
class TruckDetection:
    x: float
    y: float
    area: float
    bbox: tuple


class TruckDetector:
    def __init__(self, roi=(0.6625, 0.796875), contrast=15,
                 min_area=0.001, motion_threshold=12,
                 min_motion_fraction=0.05, min_height=8):
        self.roi = roi
        self.contrast = contrast
        self.min_area = min_area
        self.motion_threshold = motion_threshold
        self.min_motion_fraction = min_motion_fraction
        self.min_height = min_height
        self.history = deque(maxlen=3)
        self.last_mask = None

    def reset(self):
        """Clear history if the robot changes its waiting position."""
        self.history.clear()
        self.last_mask = None

    def detect(self, frame):
        if frame is None:
            self.reset()
            return None

        H, W = frame.shape[:2]
        w, h = 480, 320
        gray = cv2.cvtColor(cv2.resize(frame, (w, h),
                            interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        y0, y1 = (round(f * h) for f in self.roi)
        road = gray[y0:y1].astype(np.float32)

        # Estimate road brightness; limit the impact of a bright horizontal line.
        background = np.minimum(np.median(road, axis=1, keepdims=True),
                                np.median(road) + 8.0)
        # One-sided difference: bright white markings are NOT foreground.
        mask = np.zeros_like(gray)
        mask[y0:y1] = ((background - road) > self.contrast).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                                np.ones((9, 7), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                                np.ones((3, 3), np.uint8))
        self.last_mask = np.zeros_like(gray)

        # Motion must support a candidate, but retain the whole contour so its
        # centroid is not biased towards just the moving edges of the truck.
        if not self.history:
            self.history.append(gray)
            return None
        motion = (cv2.absdiff(gray, self.history[0]) >
                  self.motion_threshold).astype(np.uint8) * 255
        self.history.append(gray)
        motion = cv2.dilate(motion, np.ones((5, 5), np.uint8))
        motion[:y0] = 0
        motion[y1:] = 0

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(contours, key=cv2.contourArea, reverse=True):
            area = cv2.contourArea(c) / (w * h)
            x, y, bw, bh = cv2.boundingRect(c)
            if area < self.min_area or bh < self.min_height:
                continue
            candidate = np.zeros_like(gray)
            cv2.drawContours(candidate, [c], -1, 255, cv2.FILLED)
            overlap = cv2.countNonZero(cv2.bitwise_and(candidate, motion))
            if overlap < max(20, self.min_motion_fraction * cv2.countNonZero(candidate)):
                continue
            self.last_mask = candidate
            return TruckDetection(
                (x + bw / 2) / w, (y + bh / 2) / h, area,
                (round(x * W / w), round(y * H / h),
                 round(bw * W / w), round(bh * H / h)))
        return None
