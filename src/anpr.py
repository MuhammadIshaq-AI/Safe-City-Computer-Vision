"""
ANPR (Automatic Number Plate Recognition) pipeline.

Detects license plates in a video with YOLO11, reads the plate text with
EasyOCR, and writes an annotated output video. Built to hold up under
mixed road conditions (low light, glare, rain, motion blur) via light
per-crop preprocessing before OCR.

Usage:
    python src/anpr.py --source videos/traffic.mp4 --weights models/license_plate_yolo11.pt

Runs on GPU automatically when CUDA is available.
"""
from __future__ import annotations

import argparse
import re
import time
from collections import deque
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import torch
from ultralytics import YOLO

# ---------------------------------------------------------------------------
# OCR helpers
# ---------------------------------------------------------------------------

# EasyOCR is imported lazily inside PlateReader so the module still imports
# (e.g. for --help) even before easyocr is installed.

_PLATE_CHARS = re.compile(r"[^A-Z0-9]")


def clean_plate_text(text: str) -> str:
    """Uppercase and strip anything that is not A-Z or 0-9."""
    return _PLATE_CHARS.sub("", text.upper())


def preprocess_for_ocr(
    crop: np.ndarray,
    clahe: cv2.CLAHE | None = None,
) -> np.ndarray:
    """Enhance a plate crop to improve OCR under poor conditions.

    Converts to grayscale, upscales small crops, and applies CLAHE to
    normalise contrast against glare / shadows / night footage.
    """
    if crop.size == 0:
        return crop
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    # Upscale small plates so characters have enough pixels for OCR.
    h, w = gray.shape[:2]
    if max(h, w) < 200:
        scale = 200.0 / max(h, w)
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    # Contrast Limited Adaptive Histogram Equalisation - robust to uneven light.
    if clahe is None:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


class PlateReader:
    """Thin wrapper around EasyOCR that returns cleaned plate strings."""

    def __init__(self, use_gpu: bool) -> None:
        import easyocr  # lazy import

        self.reader = easyocr.Reader(["en"], gpu=use_gpu)
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def read(self, crop: np.ndarray) -> tuple[str, float]:
        """Return (best_text, confidence) for a plate crop, or ("", 0.0)."""
        prepped = preprocess_for_ocr(crop, self._clahe)
        if prepped.size == 0:
            return "", 0.0
        results = self.reader.readtext(prepped, detail=1, paragraph=False)
        if not results:
            return "", 0.0
        # Combine detected fragments, weighting by confidence.
        best_text, best_conf = "", 0.0
        for _bbox, text, conf in results:
            cleaned = clean_plate_text(text)
            if len(cleaned) >= 3 and conf > best_conf:
                best_text, best_conf = cleaned, float(conf)
        return best_text, best_conf


class AnprEngine:
    """Pre-loaded YOLO + EasyOCR for reuse across jobs (avoids reload overhead)."""

    def __init__(self, weights: str) -> None:
        self.weights = weights
        self.device: int | str = 0 if torch.cuda.is_available() else "cpu"
        self.use_cuda = self.device == 0
        self.device_name = (
            torch.cuda.get_device_name(0) if self.use_cuda else "CPU"
        )
        print(f"[engine] Device: {self.device_name}")
        print(f"[engine] Loading YOLO weights: {weights}")
        self.model = YOLO(weights)
        print("[engine] Loading EasyOCR (first run downloads the model)...")
        self.reader = PlateReader(use_gpu=self.use_cuda)
        print("[engine] Ready")


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------

def draw_label(frame: np.ndarray, box, text: str, det_conf: float) -> None:
    """Draw a detection box with a text label above it."""
    x1, y1, x2, y2 = map(int, box)
    color = (0, 220, 0)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    label = text if text else "plate"
    label = f"{label} ({det_conf:.2f})"
    (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    ytop = max(0, y1 - th - baseline - 4)
    cv2.rectangle(frame, (x1, ytop), (x1 + tw + 4, y1), color, -1)
    cv2.putText(
        frame, label, (x1 + 2, y1 - baseline - 2),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA,
    )


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run(
    source: str,
    weights: str,
    out_path: str,
    conf: float,
    ocr_every: int,
    no_ocr: bool,
    on_progress: Callable[[dict], None] | None = None,
    on_frame: Callable[[np.ndarray, int], None] | None = None,
    on_sighting: Callable[[dict], None] | None = None,
    engine: AnprEngine | None = None,
    imgsz: int = 480,
    detect_every: int = 2,
    max_ocr_per_frame: int = 2,
) -> dict:
    if engine is not None:
        model = engine.model
        reader = None if no_ocr else engine.reader
        device = engine.device
        dev_name = engine.device_name
        use_cuda = engine.use_cuda
    else:
        device = 0 if torch.cuda.is_available() else "cpu"
        use_cuda = device == 0
        dev_name = torch.cuda.get_device_name(0) if use_cuda else "CPU"
        print(f"[setup] Device: {dev_name}")
        print(f"[setup] Loading YOLO weights: {weights}")
        model = YOLO(weights)
        reader = None
        if not no_ocr:
            print("[setup] Loading EasyOCR (first run downloads the model)...")
            reader = PlateReader(use_gpu=use_cuda)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"[error] Could not open video source: {source}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    print(f"[setup] Input: {w}x{h} @ {fps:.1f} fps, {total or '?'} frames")

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
    )

    # Cache last OCR text per rough box location so labels stay stable
    # between OCR frames (OCR every frame is expensive).
    last_texts: deque = deque(maxlen=50)
    last_detections: list[tuple[float, float, float, float, float]] = []

    frame_idx = 0
    plate_hits = 0
    detected_plates: set[str] = set()
    t0 = time.time()
    use_half = use_cuda

    def _emit_progress() -> None:
        if on_progress is None:
            return
        elapsed = time.time() - t0
        proc_fps = frame_idx / elapsed if elapsed else 0.0
        percent = round(100 * frame_idx / total) if total else 0
        on_progress({
            "frame": frame_idx,
            "total": total,
            "percent": percent,
            "plate_hits": plate_hits,
            "unique_plates": sorted(detected_plates),
            "fps": round(proc_fps, 1),
        })

    with torch.inference_mode():
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1

            run_detect = (
                detect_every <= 1
                or frame_idx % detect_every == 0
                or not last_detections
            )
            if run_detect:
                results = model.predict(
                    frame,
                    conf=conf,
                    device=device,
                    verbose=False,
                    imgsz=imgsz,
                    half=use_half,
                )[0]
                last_detections = [
                    (*det.xyxy[0].tolist(), float(det.conf[0]))
                    for det in results.boxes
                ]

            do_ocr = reader is not None and (frame_idx % ocr_every == 0)
            ocr_budget = max_ocr_per_frame

            for x1, y1, x2, y2, det_conf in last_detections:
                text = _nearest_cached(last_texts, int(x1), int(y1))

                if do_ocr and not text and ocr_budget > 0:
                    pad = 4
                    cy1, cy2 = max(0, int(y1) - pad), min(h, int(y2) + pad)
                    cx1, cx2 = max(0, int(x1) - pad), min(w, int(x2) + pad)
                    crop = frame[cy1:cy2, cx1:cx2]
                    text, _ocr_conf = reader.read(crop)
                    ocr_budget -= 1
                    if text:
                        plate_hits += 1
                        detected_plates.add(text)
                        last_texts.append((int(x1), int(y1), text))
                        if on_sighting is not None:
                            on_sighting({
                                "plate_number": text,
                                "frame_number": frame_idx,
                                "video_timestamp_s": round(frame_idx / fps, 2),
                                "confidence": det_conf,
                            })

                elif text and on_sighting is not None:
                    on_sighting({
                        "plate_number": text,
                        "frame_number": frame_idx,
                        "video_timestamp_s": round(frame_idx / fps, 2),
                        "confidence": det_conf,
                    })

                draw_label(frame, (x1, y1, x2, y2), text, det_conf)

            if on_frame is not None:
                on_frame(frame, frame_idx)

            writer.write(frame)

            if frame_idx % 5 == 0 or frame_idx == total:
                _emit_progress()

            if frame_idx % 30 == 0:
                elapsed = time.time() - t0
                proc_fps = frame_idx / elapsed if elapsed else 0
                pct = f"{100 * frame_idx / total:.0f}%" if total else "?"
                print(f"[run] frame {frame_idx}/{total or '?'} ({pct}) "
                      f"| {proc_fps:.1f} fps | plate reads: {plate_hits}")

    cap.release()
    writer.release()
    elapsed = time.time() - t0
    summary = {
        "frames": frame_idx,
        "elapsed_s": round(elapsed, 1),
        "fps": round(frame_idx / elapsed, 1) if elapsed else 0.0,
        "plate_hits": plate_hits,
        "unique_plates": sorted(detected_plates),
        "output": out_path,
        "device": dev_name,
    }
    print(f"\n[done] Processed {frame_idx} frames in {elapsed:.1f}s "
          f"({summary['fps']} fps)")
    print(f"[done] Total plate text reads: {plate_hits}")
    print(f"[done] Output written to: {out_path}")
    return summary


def _nearest_cached(cache: deque, x: int, y: int, tol: int = 60) -> str:
    """Return the most recent cached plate text near (x, y)."""
    for cx, cy, text in reversed(cache):
        if abs(cx - x) <= tol and abs(cy - y) <= tol:
            return text
    return ""


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="YOLO11 + EasyOCR license plate recognition")
    p.add_argument("--source", required=True, help="Path to input video")
    p.add_argument("--weights", default="models/license_plate_yolo11.pt",
                   help="Path to YOLO11 plate weights")
    p.add_argument("--out", default="output/annotated.mp4", help="Output video path")
    p.add_argument("--conf", type=float, default=0.35, help="Detection confidence threshold")
    p.add_argument("--ocr-every", type=int, default=6,
                   help="Run OCR every N frames (1 = every frame)")
    p.add_argument("--detect-every", type=int, default=2,
                   help="Run YOLO every N frames; reuse boxes in between")
    p.add_argument("--imgsz", type=int, default=480,
                   help="YOLO inference size (smaller = faster)")
    p.add_argument("--max-ocr", type=int, default=2,
                   help="Max OCR calls per OCR frame")
    p.add_argument("--no-ocr", action="store_true", help="Detection only, skip OCR")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        args.source, args.weights, args.out, args.conf,
        args.ocr_every, args.no_ocr,
        imgsz=args.imgsz,
        detect_every=args.detect_every,
        max_ocr_per_frame=args.max_ocr,
    )
