"""Estimate a local road centreline from a level, forward-facing camera."""

from dataclasses import dataclass
import math

import cv2
import numpy as np


@dataclass(frozen=True)
class RoadEstimate:
    stamp: float
    confidence: float = 0.0
    bearing: float = 0.0
    heading: float = 0.0
    curvature: float = 0.0
    pixels: tuple = ()
    near_heading: float = 0.0


class RoadDetector:
    """Segment pavement and fit lateral position as a function of range."""

    def __init__(self, config):
        self.config = config
        self.kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (config.morphology_size, config.morphology_size)
        )
        self.marking_kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (1, config.marking_gap_size)
        )

    def detect(self, image, stamp):
        cfg = self.config
        width = min(cfg.image_width, image.shape[1])
        height = round(image.shape[0] * width / image.shape[1])
        frame = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        top = round(cfg.roi_top * height)
        hsv = cv2.cvtColor(frame[top:], cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (0, 0, cfg.value_min), (179, cfg.saturation_max, cfg.value_max))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)
        # Join pavement above and below thin transverse markings.
        # A one-column kernel avoids joining adjacent patches across the road.
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.marking_kernel)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        rows = np.linspace(round(cfg.sample_bottom * (height - 1)) - top, 0,
                           cfg.sample_rows).round().astype(int)

        best = RoadEstimate(stamp)
        selected = np.zeros_like(mask)
        best_score = 0.0
        for label in range(1, count):
            if stats[label, cv2.CC_STAT_AREA] < cfg.min_component_fraction * mask.size:
                continue
            component = labels == label
            # Require near-field support and prefer connected rows over sheer area.
            if not component[rows[:max(3, len(rows) // 4)]].any():
                continue
            estimate = self._estimate(component, rows, top, width, height, stamp)
            if estimate.pixels:
                near_x = estimate.pixels[0][0]
                score = estimate.confidence * (1.0 - 0.35 * abs(2 * near_x / width - 1))
                if score > best_score:
                    best, selected, best_score = estimate, component.astype(np.uint8) * 255, score

        # The lower part shows the selected component. On failure show candidates.
        debug_mask = np.zeros((height, width), dtype=np.uint8)
        debug_mask[top:] = selected if best.pixels else mask
        return best, frame, debug_mask

    def _estimate(self, component, rows, top, width, height, stamp):
        cfg = self.config
        pixels = []
        quality = []
        clipped_rows = []
        focal = width / (2 * math.tan(math.radians(cfg.horizontal_fov_deg) / 2))
        last_center = (width - 1) / 2
        for row in rows:
            # A connected region can intersect one row in several separate runs.
            edges = np.flatnonzero(np.diff(np.r_[False, component[row], False]))
            if len(edges) == 2 and edges[0] == 0 and edges[1] == width:
                clipped_rows.append(row + top)
                continue
            row_candidates = []
            expected_width = cfg.road_width_m * (row + top - (height - 1) / 2) / cfg.camera_height_m
            for lo, hi in zip(edges[::2], edges[1::2]):
                length = hi - lo
                if length < cfg.min_row_width * width:
                    continue
                center = (lo + hi - 1) / 2
                support = 1.0
                if lo == 0:
                    center = min(center, hi - 0.5 - expected_width / 2)
                    support = 0.65
                elif hi == width:
                    center = max(center, lo - 0.5 + expected_width / 2)
                    support = 0.65
                elif length > cfg.max_row_width * width:
                    continue
                if 0 <= center < width:
                    row_candidates.append((center, support))
            if row_candidates:
                last_center, support = min(
                    row_candidates, key=lambda candidate: abs(candidate[0] - last_center)
                )
                pixels.append((last_center, int(row + top)))
                quality.append(support)
        if len(pixels) < 3:
            return RoadEstimate(stamp)

        u, v = np.asarray(pixels).T
        forward = focal * cfg.camera_height_m / (v - (height - 1) / 2)
        left = ((width - 1) / 2 - u) * forward / focal
        quality = np.asarray(quality)
        weights = np.sqrt(quality * forward[0] / forward)
        fit = self._fit(forward, left, weights)
        residuals = abs(left - fit(forward))
        inliers = residuals <= cfg.fit_residual_m
        if np.count_nonzero(inliers) < 3:
            return RoadEstimate(stamp)
        if not inliers.all():
            forward, left, weights = forward[inliers], left[inliers], weights[inliers]
            quality = quality[inliers]
            pixels = [pixel for pixel, keep in zip(pixels, inliers) if keep]
            fit = self._fit(forward, left, weights)
        # A close bend can fill the foreground with pavement. Use the farther
        # visible edges only if the same component also fills the near view.
        if pixels[0][1] < rows[len(rows) // 2] + top and sum(
            row > pixels[0][1] for row in clipped_rows
        ) < 2:
            return RoadEstimate(stamp)
        near, far = forward[0], forward[-1]
        lookahead = near + min(0.14, 0.35 * (far - near))
        near_bearing = float(np.average(np.arctan2(left[:3], forward[:3]), weights=weights[:3]))
        # Fit a local tangent independently of the distant bend. Always include
        # the closest three points, including when foreground rows are clipped.
        local_count = max(3, int(np.count_nonzero(forward <= near + 0.12)))
        local_fit = np.polynomial.Polynomial.fit(
            forward[:local_count], left[:local_count], 1, w=weights[:local_count]
        )
        near_heading = math.atan(float(local_fit.deriv()(near)))
        slope = float(fit.deriv()(lookahead))
        residual = float(np.sqrt(np.mean((left - fit(forward)) ** 2)))
        # Full-width foreground supports continuity after visible edges establish a fit.
        foreground_support = sum(row > pixels[-1][1] for row in clipped_rows)
        coverage = (float(quality.sum()) + 0.55 * foreground_support) / len(rows)
        span = min(1.0, (far - near) / 0.25)
        confidence = coverage * (0.6 + 0.4 * span) * math.exp(-residual / cfg.fit_residual_m)
        return RoadEstimate(
            stamp, confidence, near_bearing,
            math.atan(slope), float(fit.deriv(2)(lookahead)) / (1 + slope ** 2) ** 1.5,
            tuple(pixels), near_heading,
        )

    @staticmethod
    def _fit(forward, left, weights):
        # On a short visible segment the tangent is observable and curvature is weak.
        degree = 2 if len(forward) >= 5 and forward[-1] - forward[0] >= 0.18 else 1
        return np.polynomial.Polynomial.fit(forward, left, degree, w=weights)
