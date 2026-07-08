from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

try:
    import mediapipe as mp
except ImportError:  # pragma: no cover - optional dependency during early setup
    mp = None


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


class MediaPipeFaceAligner:
    """Detect face landmarks, align by eyes, and return a model-ready face crop."""

    def __init__(
        self,
        input_size: int,
        padding_ratio: float = 0.20,
        min_detection_confidence: float = 0.5,
        fallback_to_resize: bool = True,
    ) -> None:
        self.input_size = input_size
        self.padding_ratio = padding_ratio
        self.fallback_to_resize = fallback_to_resize
        if mp is None or not hasattr(mp, "solutions") or not hasattr(mp.solutions, "face_mesh"):
            self.face_mesh = None
        else:
            self.face_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=min_detection_confidence,
            )

    def close(self) -> None:
        if self.face_mesh is not None:
            self.face_mesh.close()

    def process(self, image_bgr: np.ndarray) -> np.ndarray | None:
        if image_bgr is None or image_bgr.size == 0:
            return None
        if self.face_mesh is None:
            return self._fallback(image_bgr)

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        result = self.face_mesh.process(image_rgb)
        if not result.multi_face_landmarks:
            return self._fallback(image_bgr)

        h, w = image_bgr.shape[:2]
        landmarks = result.multi_face_landmarks[0].landmark
        face_landmarks = self._to_face_landmarks(landmarks, w, h)
        return preprocess_aligned_face(
            image_bgr,
            face_landmarks,
            input_size=self.input_size,
            padding_ratio=self.padding_ratio,
        )

    def _fallback(self, image_bgr: np.ndarray) -> np.ndarray | None:
        if not self.fallback_to_resize:
            return None
        return cv2.resize(image_bgr, (self.input_size, self.input_size), interpolation=cv2.INTER_AREA)

    @staticmethod
    def _point(landmarks, indices: list[int], width: int, height: int) -> tuple[float, float]:
        xs = [landmarks[index].x * width for index in indices]
        ys = [landmarks[index].y * height for index in indices]
        return float(np.mean(xs)), float(np.mean(ys))

    @staticmethod
    def _to_face_landmarks(landmarks, width: int, height: int) -> FaceLandmarks:
        left_eye = MediaPipeFaceAligner._point(landmarks, [33, 133, 159, 145], width, height)
        right_eye = MediaPipeFaceAligner._point(landmarks, [362, 263, 386, 374], width, height)
        xs = np.array([point.x * width for point in landmarks], dtype=np.float32)
        ys = np.array([point.y * height for point in landmarks], dtype=np.float32)
        x1 = float(np.clip(xs.min(), 0, width - 1))
        y1 = float(np.clip(ys.min(), 0, height - 1))
        x2 = float(np.clip(xs.max(), 0, width - 1))
        y2 = float(np.clip(ys.max(), 0, height - 1))
        return FaceLandmarks(left_eye=left_eye, right_eye=right_eye, face_box=(x1, y1, x2 - x1, y2 - y1))
