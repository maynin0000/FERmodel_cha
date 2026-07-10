from __future__ import annotations

import argparse
import os
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
os.chdir(PROJECT_ROOT)

from fer_model.config import load_config
from fer_model.preprocessing import MediaPipeFaceAligner
from fer_model.smoothing import EmaSmoother


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run realtime FER webcam demo with ONNX Runtime.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--onnx", default=None, help="Override ONNX model path.")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--ema-alpha", type=float, default=None)
    parser.add_argument("--unknown-threshold", type=float, default=None)
    parser.add_argument("--negative-threshold", type=float, default=None)
    parser.add_argument("--face-confidence", type=float, default=0.35)
    parser.add_argument("--tracking-confidence", type=float, default=0.35)
    parser.add_argument("--trigger-window", type=int, default=None)
    parser.add_argument("--trigger-min-hits", type=int, default=None)
    parser.add_argument("--trigger-min-confidence", type=float, default=None)
    parser.add_argument(
        "--fallback-to-resize",
        action="store_true",
        default=None,
        help="Resize full frame when no face is found.",
    )
    parser.add_argument(
        "--no-fallback-to-resize",
        action="store_false",
        dest="fallback_to_resize",
        help="Skip inference when no face is found.",
    )
    return parser.parse_args()


def softmax(logits: np.ndarray) -> np.ndarray:
    logits = logits.astype(np.float32)
    logits = logits - np.max(logits)
    exp = np.exp(logits)
    return exp / np.sum(exp)


def face_to_tensor(face_bgr: np.ndarray, mean: list[float], std: list[float]) -> np.ndarray:
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    image = face_rgb.astype(np.float32) / 255.0
    image = (image - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
    image = np.transpose(image, (2, 0, 1))
    return image[np.newaxis, ...].astype(np.float32)


def candidate_from_probs(
    probs: np.ndarray,
    class_names: list[str],
    unknown_threshold: float,
    negative_threshold: float,
) -> tuple[str | None, int, float, str]:
    pred_index = int(np.argmax(probs))
    pred_name = class_names[pred_index]
    confidence = float(probs[pred_index])

    if confidence < unknown_threshold:
        return None, pred_index, confidence, "hold:low_confidence"
    if pred_name == "negative" and confidence < negative_threshold:
        return None, pred_index, confidence, "hold:weak_negative"
    return pred_name, pred_index, confidence, "accept"


class StableEmotionPolicy:
    def __init__(self, window: int, min_hits: int, min_confidence: float, initial: str = "unknown") -> None:
        self.window = window
        self.min_hits = min_hits
        self.min_confidence = min_confidence
        self.displayed = initial
        self.history: deque[tuple[str, float]] = deque()

    def update(self, candidate: str | None, confidence: float) -> str:
        if candidate is None:
            return self.displayed

        self.history.append((candidate, confidence))
        while len(self.history) > self.window:
            self.history.popleft()

        hits = [conf for name, conf in self.history if name == candidate]
        if len(hits) >= self.min_hits and float(np.mean(hits)) >= self.min_confidence:
            self.displayed = candidate
        return self.displayed


def draw_text(frame: np.ndarray, lines: list[str]) -> None:
    x, y = 16, 32
    for line in lines:
        cv2.putText(frame, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        y += 28


def draw_face_preview(frame: np.ndarray, face_bgr: np.ndarray) -> None:
    preview_size = 144
    preview = cv2.resize(face_bgr, (preview_size, preview_size), interpolation=cv2.INTER_NEAREST)
    x2 = frame.shape[1] - 16
    y1 = 16
    x1 = x2 - preview_size
    y2 = y1 + preview_size
    frame[y1:y2, x1:x2] = preview
    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 2)
    cv2.putText(frame, "aligned crop", (x1, y2 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


def draw_face_box(frame: np.ndarray, face_box: tuple[float, float, float, float] | None) -> None:
    if face_box is None:
        return
    x, y, w, h = face_box
    x1, y1 = int(x), int(y)
    x2, y2 = int(x + w), int(y + h)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (80, 255, 80), 2)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    raw = cfg.raw
    runtime_cfg = raw["runtime_policy"]
    preprocessing_cfg = raw["data"]["preprocessing"]
    class_names = cfg.class_names

    onnx_path = Path(args.onnx or raw["export"]["onnx_path"])
    checkpoint_path = Path(raw["export"]["checkpoint"])
    if checkpoint_path.exists() and onnx_path.exists() and onnx_path.stat().st_mtime < checkpoint_path.stat().st_mtime:
        print("WARNING: ONNX file is older than checkpoint. Run export_onnx.py before demo.")

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    ema = EmaSmoother(alpha=args.ema_alpha if args.ema_alpha is not None else float(runtime_cfg["ema_alpha"]))
    policy = StableEmotionPolicy(
        window=args.trigger_window if args.trigger_window is not None else int(runtime_cfg["trigger_window"]),
        min_hits=args.trigger_min_hits if args.trigger_min_hits is not None else int(runtime_cfg["trigger_min_hits"]),
        min_confidence=(
            args.trigger_min_confidence
            if args.trigger_min_confidence is not None
            else float(runtime_cfg["trigger_min_confidence"])
        ),
    )
    unknown_threshold = (
        args.unknown_threshold if args.unknown_threshold is not None else float(runtime_cfg["unknown_threshold"])
    )
    negative_threshold = (
        args.negative_threshold if args.negative_threshold is not None else float(runtime_cfg["negative_threshold"])
    )

    aligner = MediaPipeFaceAligner(
        input_size=cfg.input_size,
        padding_ratio=float(preprocessing_cfg["padding_ratio"]),
        min_detection_confidence=args.face_confidence,
        min_tracking_confidence=args.tracking_confidence,
        fallback_to_resize=False if args.fallback_to_resize is None else bool(args.fallback_to_resize),
        static_image_mode=False,
    )
    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera index {args.camera}")

    print("Press q or ESC to quit.")
    print(f"unknown_threshold={unknown_threshold:.2f} negative_threshold={negative_threshold:.2f}")

    last_time = time.perf_counter()
    fps = 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            # OpenCV gives BGR frames. The aligner owns the BGR->RGB conversion for MediaPipe.
            processed_face = aligner.process_with_status(frame)
            raw_name = "no_face"
            smooth_name = "no_face"
            confidence = 0.0
            reason = "hold:no_face"
            displayed = policy.displayed
            probs_line = "probs: waiting"
            candidate_name = "none"
            crop_status = "face: not detected"

            if processed_face is not None and processed_face.detected:
                face = processed_face.image
                tensor = face_to_tensor(face, raw["data"]["mean"], raw["data"]["std"])
                logits = session.run([output_name], {input_name: tensor})[0][0]
                raw_probs = softmax(logits)
                raw_index = int(np.argmax(raw_probs))
                raw_name = class_names[raw_index]

                smooth_probs = ema.update(raw_probs)
                candidate, smooth_index, confidence, reason = candidate_from_probs(
                    smooth_probs,
                    class_names,
                    unknown_threshold=unknown_threshold,
                    negative_threshold=negative_threshold,
                )
                smooth_name = class_names[smooth_index]
                candidate_name = candidate if candidate is not None else "hold"
                probs_line = " ".join(
                    f"{name[:3]}:{float(prob):.2f}" for name, prob in zip(class_names, smooth_probs)
                )
                displayed = policy.update(candidate, confidence)
                crop_status = "face: detected"
                draw_face_box(frame, processed_face.face_box)
                draw_face_preview(frame, face)
            elif processed_face is not None and not processed_face.detected:
                crop_status = "face: fallback ignored"
                policy.displayed = "no_face"
                policy.history.clear()
                ema.value = None
                displayed = policy.displayed
            else:
                policy.displayed = "no_face"
                policy.history.clear()
                ema.value = None
                displayed = policy.displayed

            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - last_time, 1e-6))
            last_time = now

            draw_text(
                frame,
                [
                    f"display: {displayed}",
                    f"raw: {raw_name}",
                    f"smoothed: {smooth_name} {confidence:.2f}",
                    f"candidate: {candidate_name}",
                    f"policy: {reason}",
                    crop_status,
                    probs_line,
                    f"fps: {fps:.1f}",
                ],
            )
            cv2.imshow("FER webcam demo", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
    finally:
        cap.release()
        aligner.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
