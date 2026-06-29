import cv2
import numpy as np

from src.mediapipe_hands import landmark_list


def bbox_from_landmarks(hand_landmarks, image_shape, margin=0.35):
    height, width = image_shape[:2]
    landmarks = landmark_list(hand_landmarks)

    xs = np.array([landmark.x for landmark in landmarks], dtype=np.float32) * width
    ys = np.array([landmark.y for landmark in landmarks], dtype=np.float32) * height

    x_min = float(np.min(xs))
    y_min = float(np.min(ys))
    x_max = float(np.max(xs))
    y_max = float(np.max(ys))

    box_width = max(1.0, x_max - x_min)
    box_height = max(1.0, y_max - y_min)
    side = max(box_width, box_height) * (1.0 + 2.0 * margin)
    center_x = (x_min + x_max) / 2.0
    center_y = (y_min + y_max) / 2.0

    x1 = int(round(center_x - side / 2.0))
    y1 = int(round(center_y - side / 2.0))
    x2 = int(round(center_x + side / 2.0))
    y2 = int(round(center_y + side / 2.0))

    x1 = max(0, min(width - 1, x1))
    y1 = max(0, min(height - 1, y1))
    x2 = max(x1 + 1, min(width, x2))
    y2 = max(y1 + 1, min(height, y2))
    return x1, y1, x2, y2


def pad_to_square(image):
    height, width = image.shape[:2]
    if height == width:
        return image

    size = max(height, width)
    top = (size - height) // 2
    bottom = size - height - top
    left = (size - width) // 2
    right = size - width - left
    return cv2.copyMakeBorder(
        image,
        top,
        bottom,
        left,
        right,
        borderType=cv2.BORDER_REPLICATE,
    )


def crop_hand(image_bgr, hand_landmarks, margin=0.35, min_size=32):
    x1, y1, x2, y2 = bbox_from_landmarks(hand_landmarks, image_bgr.shape, margin=margin)
    crop = image_bgr[y1:y2, x1:x2]
    if crop.size == 0 or crop.shape[0] < min_size or crop.shape[1] < min_size:
        return None, (x1, y1, x2, y2)

    return pad_to_square(crop), (x1, y1, x2, y2)
