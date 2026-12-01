"""ENPH353 clue reader: OpenCV preprocessing + a trained TorchScript classifier."""
from pathlib import Path
import cv2
import numpy as np

CHARS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
CLUE_IDS = {'SIZE': 1, 'VICTIM': 2, 'CRIME': 3, 'TIME': 4,
            'PLACE': 5, 'MOTIVE': 6, 'WEAPON': 7, 'BANDIT': 8}
IMAGE_SIZE = 32


def normalize_glyph(mask):
    """Tight crop, preserve aspect ratio, center white foreground on black."""
    ys, xs = np.where(mask > 0)
    if not len(xs):
        return np.zeros((IMAGE_SIZE, IMAGE_SIZE), np.uint8)
    crop = mask[ys.min():ys.max()+1, xs.min():xs.max()+1]
    h, w = crop.shape
    scale = 24 / max(h, w)
    w2, h2 = max(1, round(w*scale)), max(1, round(h*scale))
    crop = cv2.resize(crop, (w2, h2), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    result = np.zeros((IMAGE_SIZE, IMAGE_SIZE), np.uint8)
    x, y = (IMAGE_SIZE-w2)//2, (IMAGE_SIZE-h2)//2
    result[y:y+h2, x:x+w2] = crop
    return result


def order_corners(points):
    p = np.asarray(points, dtype=np.float32).reshape(4, 2)
    # Assumes an upright board, viewed without severe roll or grazing angle.
    by_y = p[np.argsort(p[:, 1])]
    top = by_y[:2][np.argsort(by_y[:2, 0])]
    bottom = by_y[2:][np.argsort(by_y[2:, 0])]
    return np.array([top[0], top[1], bottom[1], bottom[0]], np.float32)


def detect_board(frame, min_width=100):
    """Return best outer blue-board quadrilateral and debug mask, or None."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv,np.array([105, 80, 30]),np.array([140, 255, 255]))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5,5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    h, w = frame.shape[:2]
    for c in contours:
        x, y, bw, bh = cv2.boundingRect(c)
        area = cv2.contourArea(c)
        if bw < min_width or bh < 55 or area < 1200 or area > .85*w*h:
            continue
        if x <= 1 or y <= 1 or x+bw >= w-1 or y+bh >= h-1:
            continue  # clipped board
        if not .45 <= bw/bh <= 2.8:
            continue
        hull = cv2.convexHull(c)
        peri = cv2.arcLength(hull, True)
        quad = None
        for eps in (.015, .025, .04, .06):
            approx = cv2.approxPolyDP(hull, eps*peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                quad = order_corners(approx)
                break
        if quad is None:
            continue
        if area / max(cv2.contourArea(quad), 1) < .65:
            continue
        candidates.append((area, quad))
    return (max(candidates, key=lambda item: item[0])[1] if candidates else None), mask


def rectify_board(frame, corners):
    """Map the outer 0.20 m x 0.16 m board to an upright 800 x 640 image."""
    dst = np.float32([[0,0], [799,0], [799,639], [0,639]])
    H = cv2.getPerspectiveTransform(order_corners(corners), dst)
    return cv2.warpPerspective(
    frame, H, (800, 640),
    flags=cv2.INTER_CUBIC)



def extract_texture(board, texture_size=(600, 400)):
    """Automatically detect and rectify the inner clue banner."""

    h, w = board.shape[:2]

    # Detect the blue outer border
    hsv = cv2.cvtColor(board, cv2.COLOR_BGR2HSV)

    blue_mask = cv2.inRange(
        hsv,
        np.array([110, 150, 30]),
        np.array([135, 255, 255])
    )

    # Invert the mask to isolate the non-blue interior
    inner_mask = cv2.bitwise_not(blue_mask)

    # Remove small holes caused by blue characters
    kernel = np.ones((7, 7), np.uint8)

    inner_mask = cv2.morphologyEx(
        inner_mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    contours, _ = cv2.findContours(
        inner_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    candidates = []

    for c in contours:

        area = cv2.contourArea(c)
        x, y, bw, bh = cv2.boundingRect(c)

        # Reject small regions
        if area < 0.30 * w * h:
            continue

        # Reject regions touching the outer image boundary
        if x <= 2 or y <= 2:
            continue

        if x + bw >= w - 2 or y + bh >= h - 2:
            continue

        hull = cv2.convexHull(c)
        perimeter = cv2.arcLength(hull, True)

        for eps in (0.015, 0.025, 0.04, 0.06):

            approx = cv2.approxPolyDP(
                hull, eps * perimeter, True
            )

            if len(approx) == 4 and cv2.isContourConvex(approx):

                candidates.append(
                    (area, order_corners(approx))
                )

                break

    # Use the largest valid inner rectangle
    if candidates:

        corners = max(
            candidates,
            key=lambda item: item[0]
        )[1]

        tw, th = texture_size

        dst = np.float32([
            [0, 0],
            [tw - 1, 0],
            [tw - 1, th - 1],
            [0, th - 1]
        ])

        H = cv2.getPerspectiveTransform(corners, dst)

        return cv2.warpPerspective(
            board,
            H,
            (tw, th),
            flags=cv2.INTER_CUBIC
        )

    # Fallback crop if automatic detection fails
    crop = board[
        round(h * 0.08):round(h * 0.92),
        round(w * 0.12):round(w * 0.87)
    ]

    return cv2.resize(
        crop,
        tuple(texture_size),
        interpolation=cv2.INTER_CUBIC
    )


def blue_text_mask(row):
    # Blue excess rather than grayscale helps separate the blue text from the white background.
    b,g,r = cv2.split(row.astype(np.int16))
    excess = np.clip(b - np.maximum(g,r), 0, 255).astype(np.uint8)
    threshold, _ = cv2.threshold(excess, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return np.where(excess > max(8, threshold), 255, 0).astype(np.uint8)


def segment_row(texture, kind):
    """Crop the expected text region and segment connected glyphs, left to right."""
    h,w = texture.shape[:2]
    # Pixel coordinates are based on the official generator's 90 px font.
    # The margins allow small errors after perspective correction.
    if kind == 'type':
      x0, y0, x1, y1 = (
          int(0.37 * w),
          int(0.05 * h),
          int(0.99 * w),
          int(0.40 * h)
      )

    else:
        x0, y0, x1, y1 = (
            int(0.01 * w),
            int(0.55 * h),
            int(0.99 * w),
            int(0.97 * h)
        )
    row = texture[y0:y1, x0:x1]
    if not row.size:
        return [], [], np.zeros((1,1), np.uint8), row
    mask = blue_text_mask(row)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    boxes = []

    for x, y, bw, bh, area in stats[1:]:
        if 23 <= bh <= 100 and 3 <= bw <= 65 and area >= 45:
            boxes.append((
                int(x),
                int(y),
                int(bw),
                int(bh)
            ))
    boxes.sort(key=lambda b: b[0])
    glyphs = [
            normalize_glyph(mask[y:y+bh, x:x+bw])
            for x, y, bw, bh in boxes
        ]
    return glyphs, boxes, mask, row

def restore_spaces(text, boxes):
    """Recover spaces using monospaced character spacing."""

    if len(text) < 2 or len(text) != len(boxes):
        return text

    centers = np.array([
        x + bw / 2
        for x, y, bw, bh in boxes
    ])

    gaps = np.diff(centers)

    # Estimate normal character spacing
    pitch = np.median(gaps)

    if pitch <= 0:
        return text

    result = text[0]

    for i, gap in enumerate(gaps):
        if gap > 1.6 * pitch:
            result += ' '

        result += text[i + 1]

    return result



class ClueReader:
    def __init__(self, model_path, texture_size=(600,400), min_width=100):
        import torch
        self.model = torch.jit.load(str(model_path), map_location='cpu').eval()
        self.texture_size = tuple(texture_size)
        self.min_width = min_width

    def classify(self, glyphs):
        import torch
        if not glyphs:
            return '', []
        x = torch.from_numpy(np.stack(glyphs)).float().unsqueeze(1)/255.0
        with torch.inference_mode():
            probabilities = torch.softmax(self.model(x), dim=1)
            confidence, index = probabilities.max(dim=1)
        return ''.join(CHARS[i] for i in index.tolist()), confidence.tolist()

    def read_texture(self, texture, min_confidence=.80):
        rows = {}
        for kind in ('type','value'):
            glyphs, boxes, mask, row = segment_row(texture, kind)
            text, confidence = self.classify(glyphs)
            if kind == 'value':
              text = restore_spaces(text, boxes)
            rows[kind] = dict(text=text, confidence=confidence, boxes=boxes,
                              mask=mask, row=row, glyphs=glyphs)
        clue_type = rows['type']['text']
        value = rows['value']['text']
        confidences = rows['type']['confidence'] + rows['value']['confidence']
        confidence = min(confidences, default=0.0)
        clue_id = CLUE_IDS.get(clue_type)
        accepted = clue_id is not None and 1 <= len(value) <= 12 and confidence >= min_confidence
        return dict(clue_type=clue_type, clue_id=clue_id, value=value,
                    confidence=confidence, accepted=accepted, rows=rows, texture=texture)

    def read(self, frame, corners=None, min_confidence=.80):
        if corners is None:
            corners, mask = detect_board(frame, self.min_width)
        else:
            mask = None
        if corners is None:
            return dict(accepted=False, reason='No complete blue board detected', board_mask=mask)
        board = rectify_board(frame, corners)
        texture = extract_texture(board, self.texture_size)
        result = self.read_texture(texture, min_confidence)
        result.update(corners=corners, board_mask=mask, board=board)
        return result
