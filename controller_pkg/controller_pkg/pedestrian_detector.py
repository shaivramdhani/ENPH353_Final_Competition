import cv2
import numpy as np


def detect_pedestrian(frame):

    frame = cv2.resize(frame, (720, 480))
    height, width = frame.shape[:2]

    debug = frame.copy()

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # HSV thresholds for the pedestrian's jeans
    lower_blue = np.array([96, 70, 35])
    upper_blue = np.array([113, 255, 155])

    mask = cv2.inRange(hsv, lower_blue, upper_blue)

    # Restrict detection to the relevant vertical region
    mask[:int(0.42 * height), :] = 0
    mask[int(0.85 * height):, :] = 0

    # Remove small noise
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        np.ones((3, 3), np.uint8)
    )

    # Connect nearby regions
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        np.ones((5, 5), np.uint8)
    )

    # Identify connected regions
    num_labels, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(mask)
    )

    pedestrian = None
    largest_area = 0

    for i in range(1, num_labels):

        x, y, w, h, area = stats[i]

        # Ignore small objects
        if area < 250:
            continue

        if area > largest_area:

            largest_area = area

            pedestrian = {
                "x": (x + w / 2) / width,
                "y": (y + h / 2) / height,
                "area": int(area),
                "bbox": (x, y, w, h)
            }

    # Draw detection
    if pedestrian is not None:

        x, y, w, h = pedestrian["bbox"]

        cv2.rectangle(
            debug,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        cv2.putText(
            debug,
            f"Pedestrian: {pedestrian['x']:.2f}",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2
        )

    return pedestrian, debug, mask

def detect_crossing(frame):

    frame = cv2.resize(frame, (720, 480))
    height, width = frame.shape[:2]

    debug = frame.copy()

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    mask1 = cv2.inRange(
        hsv, (0, 110, 80), (10, 255, 255)
    )

    mask2 = cv2.inRange(
        hsv, (170, 110, 80), (179, 255, 255)
    )

    mask = cv2.bitwise_or(mask1, mask2)

    # Ignore the upper part of the image
    mask[:int(height * 0.4), :] = 0

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        np.ones((3, 5), np.uint8)
    )

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    crossing_y = None

    for contour in contours:

        x, y, w, h = cv2.boundingRect(contour)

        if (
            w > 0.20 * width
            and w / max(h, 1) > 3
            and cv2.contourArea(contour)
                > 0.0003 * width * height
        ):

            line_y = (y + h) / height

            if crossing_y is None or line_y > crossing_y:
                crossing_y = line_y

            cv2.rectangle(
                debug,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

    return crossing_y, debug, mask