import cv2
import numpy as np


def detect_banner(frame):

    debug_frame = frame.copy()

    # 1. Convert BGR image to HSV
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # 2. Define blue colour thresholds
    lower_blue = np.array([100, 100, 40])
    upper_blue = np.array([140, 255, 255])

    # 3. Create binary mask
    mask = cv2.inRange(hsv, lower_blue, upper_blue)

    # 4. Clean up the mask
    kernel = np.ones((5, 5), np.uint8)

    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, kernel
    )

    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, kernel
    )

    # 5. Find contours
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    best_banner = None
    largest_area = 0

    # 6. Filter contours
    for contour in contours:

        area = cv2.contourArea(contour)

        # Ignore small blue objects
        if area < 500:
            continue

        # Approximate contour as a polygon
        perimeter = cv2.arcLength(contour, True)

        corners = cv2.approxPolyDP(
            contour,
            0.03 * perimeter,
            True
        )

        # A banner should have four corners
        if len(corners) != 4:
            continue

        if not cv2.isContourConvex(corners):
            continue

        # Keep the largest valid banner
        if area > largest_area:

            largest_area = area
            best_banner = corners

    # 7. If no banner is detected
    if best_banner is None:
        return None, debug_frame, mask

    # 8. Calculate banner centre
    points = best_banner.reshape(4, 2)

    center_x = int(np.mean(points[:, 0]))
    center_y = int(np.mean(points[:, 1]))

    # 9. Draw detected banner
    cv2.drawContours(
        debug_frame,
        [best_banner],
        -1,
        (0, 255, 0),
        3
    )

    # Draw centre
    cv2.circle(
        debug_frame,
        (center_x, center_y),
        8,
        (0, 0, 255),
        -1
    )

    cv2.putText(
        debug_frame,
        "BANNER DETECTED",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    # 10. Store useful banner information
    banner = {
        "corners": points,
        "center": (center_x, center_y),
        "area": largest_area,
        "error": center_x - frame.shape[1] / 2
    }

    return banner, debug_frame, mask