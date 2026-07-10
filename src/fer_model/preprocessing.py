from __future__ import annotations

import math
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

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


@dataclass(frozen=True)
class ProcessedFace:
    image: np.ndarray
    detected: bool
    face_box: tuple[float, float, float, float] | None = None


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
        min_tracking_confidence: float = 0.5,
        fallback_to_resize: bool = True,
        static_image_mode: bool = True,
    ) -> None:
        self.input_size = input_size
        self.padding_ratio = padding_ratio
        self.fallback_to_resize = fallback_to_resize
        self.face_detection = None
        self.haar_detector = self._build_haar_detector()
        if mp is None or not hasattr(mp, "solutions") or not hasattr(mp.solutions, "face_mesh"):
            self.face_mesh = None
            print("WARNING: MediaPipe solutions API is unavailable. Falling back to OpenCV Haar face detector.")
        else:
            try:
                self.face_mesh = mp.solutions.face_mesh.FaceMesh(
                    static_image_mode=static_image_mode,
                    max_num_faces=1,
                    refine_landmarks=True,
                    min_detection_confidence=min_detection_confidence,
                    min_tracking_confidence=min_tracking_confidence,
                )
            except Exception as exc:
                self.face_mesh = None
                print(f"WARNING: MediaPipe FaceMesh failed to initialize: {exc}")

            if hasattr(mp.solutions, "face_detection"):
                try:
                    self.face_detection = mp.solutions.face_detection.FaceDetection(
                        model_selection=0,
                        min_detection_confidence=min_detection_confidence,
                    )
                except Exception as exc:
                    self.face_detection = None
                    print(f"WARNING: MediaPipe FaceDetection failed to initialize: {exc}")

    def close(self) -> None:
        if self.face_mesh is not None:
            self.face_mesh.close()
        if self.face_detection is not None:
            self.face_detection.close()

    def process(self, image_bgr: np.ndarray) -> np.ndarray | None:
        result = self.process_with_status(image_bgr)
        if result is None:
            return None
        return result.image

    def process_with_status(self, image_bgr: np.ndarray) -> ProcessedFace | None:
        if image_bgr is None or image_bgr.size == 0:
            return None
        if self.face_mesh is None:
            detected = self._detect_face_box_cv2(image_bgr)
            if detected is not None:
                return ProcessedFace(
                    image=cv2.resize(
                        crop_face(image_bgr, detected, padding_ratio=self.padding_ratio),
                        (self.input_size, self.input_size),
                        interpolation=cv2.INTER_AREA,
                    ),
                    detected=True,
                    face_box=detected,
                )
            return self._fallback(image_bgr)

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        image_rgb.flags.writeable = False
        result = self.face_mesh.process(image_rgb)
        image_rgb.flags.writeable = True
        if not result.multi_face_landmarks:
            detected = self._detect_face_box(image_rgb, image_bgr.shape[1], image_bgr.shape[0])
            if detected is None:
                detected = self._detect_face_box_cv2(image_bgr)
            if detected is not None:
                return ProcessedFace(
                    image=cv2.resize(
                        crop_face(image_bgr, detected, padding_ratio=self.padding_ratio),
                        (self.input_size, self.input_size),
                        interpolation=cv2.INTER_AREA,
                    ),
                    detected=True,
                    face_box=detected,
                )
            return self._fallback(image_bgr)

        h, w = image_bgr.shape[:2]
        landmarks = result.multi_face_landmarks[0].landmark
        face_landmarks = self._to_face_landmarks(landmarks, w, h)
        return ProcessedFace(
            image=preprocess_aligned_face(
                image_bgr,
                face_landmarks,
                input_size=self.input_size,
                padding_ratio=self.padding_ratio,
            ),
            detected=True,
            face_box=face_landmarks.face_box,
        )

    def _fallback(self, image_bgr: np.ndarray) -> ProcessedFace | None:
        if not self.fallback_to_resize:
            return None
        return ProcessedFace(
            image=cv2.resize(image_bgr, (self.input_size, self.input_size), interpolation=cv2.INTER_AREA),
            detected=False,
            face_box=None,
        )

    @staticmethod
    def _build_haar_detector():
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        ascii_path = Path(tempfile.gettempdir()) / "fer_model_haarcascade_frontalface_default.xml"
        if not ascii_path.exists():
            shutil.copyfile(cascade_path, ascii_path)
        detector = cv2.CascadeClassifier(str(ascii_path))
        return None if detector.empty() else detector

    def _detect_face_box_cv2(self, image_bgr: np.ndarray) -> tuple[float, float, float, float] | None:
        if self.haar_detector is None:
            return None
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        faces = self.haar_detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60),
        )
        if len(faces) == 0:
            return None
        x, y, w, h = max(faces, key=lambda box: box[2] * box[3])
        return float(x), float(y), float(w), float(h)

    def _detect_face_box(self, image_rgb: np.ndarray, width: int, height: int) -> tuple[float, float, float, float] | None:
        if self.face_detection is None:
            return None
        result = self.face_detection.process(image_rgb)
        if not result.detections:
            return None
        detection = max(result.detections, key=lambda item: item.score[0] if item.score else 0.0)
        box = detection.location_data.relative_bounding_box
        x = float(np.clip(box.xmin * width, 0, width - 1))
        y = float(np.clip(box.ymin * height, 0, height - 1))
        w = float(np.clip(box.width * width, 1, width - x))
        h = float(np.clip(box.height * height, 1, height - y))
        return x, y, w, h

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
