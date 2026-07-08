from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class FaceLandmarks:
    left_eye: tuple[float, float]
    right_eye: tuple[float, float]
    face_box: tuple[float, float, float, float]  # x, y, w, h


def rotate_image(image: np.ndarray, center: tuple[float, float], angle_degrees: float) -> np.ndarray:
    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D(center, angle_degrees, 1.0)
    return cv2.warpAffine(image, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def align_face_by_eyes(image: np.ndarray, landmarks: FaceLandmarks) -> np.ndarray:
    lx, ly = landmarks.left_eye
    rx, ry = landmarks.right_eye
    angle = math.degrees(math.atan2(ry - ly, rx - lx))
    x, y, w, h = landmarks.face_box
    center = (x + w / 2.0, y + h / 2.0)
    return rotate_image(image, center=center, angle_degrees=angle)


def crop_face(
    image: np.ndarray,
    face_box: tuple[float, float, float, float],
    padding_ratio: float = 0.20,
) -> np.ndarray:
    img_h, img_w = image.shape[:2]
    x, y, w, h = face_box
    pad = max(w, h) * padding_ratio
    x1 = max(0, int(x - pad))
    y1 = max(0, int(y - pad))
    x2 = min(img_w, int(x + w + pad))
    y2 = min(img_h, int(y + h + pad))
    return image[y1:y2, x1:x2]


def preprocess_aligned_face(
    image: np.ndarray,
    landmarks: FaceLandmarks,
    input_size: int,
    padding_ratio: float = 0.20,
) -> np.ndarray:
    aligned = align_face_by_eyes(image, landmarks)
    cropped = crop_face(aligned, landmarks.face_box, padding_ratio=padding_ratio)
    resized = cv2.resize(cropped, (input_size, input_size), interpolation=cv2.INTER_AREA)
    return resized
