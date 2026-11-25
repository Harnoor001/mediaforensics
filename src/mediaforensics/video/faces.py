"""Face detection, tracking and alignment for the face-manipulation detector.

* **Detection:** OpenCV's YuNet (``cv2.FaceDetectorYN``; model MIT-licensed,
  bundled in ``weights/yunet``) finds faces and five landmarks per frame.
* **Tracking:** detections in consecutive sampled frames are linked greedily
  by box overlap or centre distance, so each person becomes one track.
* **Alignment:** a similarity transform maps the landmarks onto a fixed
  template (the ArcFace layout, with room for hair, jaw and the blending
  boundary that face swaps leave), giving a 224 px crop the CLIP backbone
  scores.

The face probe sees a track as the mean and spread of its crops' features.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from mediaforensics.config import PACKAGE_DIR

logger = logging.getLogger(__name__)

YUNET_PATH = PACKAGE_DIR / "weights" / "yunet" / "face_detection_yunet_2023mar.onnx"
# ArcFace 112 x 112 landmark template: eyes, nose tip, mouth corners.
ARCFACE_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)
CROP_SIZE = 224
# Share of the crop the landmark template spans; the rest is context.
FACE_SCALE = 0.62


@dataclass
class FaceBox:
    frame: int
    time_s: float
    box: tuple[float, float, float, float]  # x, y, w, h in frame pixels
    landmarks: np.ndarray  # (5, 2)
    score: float

    @property
    def size(self) -> float:
        return float(max(self.box[2], self.box[3]))


@dataclass
class Track:
    track_id: int
    boxes: list[FaceBox] = field(default_factory=list)

    @property
    def last(self) -> FaceBox:
        return self.boxes[-1]

    @property
    def mean_size(self) -> float:
        return float(np.mean([b.size for b in self.boxes]))

    @property
    def mean_score(self) -> float:
        return float(np.mean([b.score for b in self.boxes]))


def template(size: int = CROP_SIZE, scale: float = FACE_SCALE) -> np.ndarray:
    return np.asarray((ARCFACE_112 - 56.0) * (size / 112.0) * scale + size / 2.0, np.float32)


class FaceDetector:
    """YuNet wrapper. Frames are downscaled to ``max_side`` for detection only."""

    def __init__(
        self,
        model_path: Path = YUNET_PATH,
        score_threshold: float = 0.75,
        nms_threshold: float = 0.3,
        max_side: int = 640,
        min_face: int = 32,
    ) -> None:
        import cv2

        if not model_path.is_file():
            raise FileNotFoundError(f"YuNet model not found at {model_path}")
        self._net = cv2.FaceDetectorYN.create(
            str(model_path), "", (320, 320), score_threshold, nms_threshold, 50
        )
        self.max_side = max_side
        self.min_face = min_face
        self._lock = threading.Lock()

    def detect(self, img: Image.Image, frame: int = 0, time_s: float = 0.0) -> list[FaceBox]:
        import cv2

        w, h = img.size
        scale = min(1.0, self.max_side / max(w, h))
        small = img if scale >= 1.0 else img.resize((round(w * scale), round(h * scale)))
        bgr = cv2.cvtColor(np.asarray(small.convert("RGB")), cv2.COLOR_RGB2BGR)
        with self._lock:
            self._net.setInputSize((bgr.shape[1], bgr.shape[0]))
            _, faces = self._net.detect(bgr)
        out: list[FaceBox] = []
        if faces is None:
            return out
        for row in faces:
            x, y, bw, bh = (float(v) / scale for v in row[:4])
            if max(bw, bh) < self.min_face:
                continue
            lms = np.asarray(row[4:14], np.float32).reshape(5, 2) / scale
            out.append(FaceBox(frame, time_s, (x, y, bw, bh), lms, float(row[14])))
        return out


def _iou(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def _close(a: FaceBox, b: FaceBox) -> float:
    """Similarity in [0, 1]: overlap, or nearby centres for similar-sized faces."""
    iou = _iou(a.box, b.box)
    ca = np.array([a.box[0] + a.box[2] / 2, a.box[1] + a.box[3] / 2])
    cb = np.array([b.box[0] + b.box[2] / 2, b.box[1] + b.box[3] / 2])
    dist = float(np.linalg.norm(ca - cb)) / max(a.size, b.size)
    ratio = min(a.size, b.size) / max(a.size, b.size)
    near = max(0.0, 1.0 - dist) if ratio > 0.6 else 0.0
    return max(iou, 0.8 * near)


def track_faces(per_frame: Sequence[list[FaceBox]], min_similarity: float = 0.3) -> list[Track]:
    """Link detections across frames greedily (best matches first)."""
    tracks: list[Track] = []
    for detections in per_frame:
        pairs = sorted(
            (
                (_close(t.last, d), ti, di)
                for ti, t in enumerate(tracks)
                for di, d in enumerate(detections)
                if t.last.frame < d.frame
            ),
            reverse=True,
        )
        used_t: set[int] = set()
        used_d: set[int] = set()
        for sim, ti, di in pairs:
            if sim < min_similarity or ti in used_t or di in used_d:
                continue
            tracks[ti].boxes.append(detections[di])
            used_t.add(ti)
            used_d.add(di)
        for di, d in enumerate(detections):
            if di not in used_d:
                tracks.append(Track(track_id=len(tracks), boxes=[d]))
    return tracks


def main_tracks(tracks: list[Track], n_frames: int, max_tracks: int = 4) -> list[Track]:
    """Tracks worth scoring: seen in at least two frames (or the only frame), largest first."""
    need = 2 if n_frames > 2 else 1
    good = [t for t in tracks if len(t.boxes) >= need]
    good.sort(key=lambda t: (len(t.boxes), t.mean_size), reverse=True)
    out = good[:max_tracks]
    for i, t in enumerate(out):
        t.track_id = i
    return out


def align(img: Image.Image, landmarks: np.ndarray, size: int = CROP_SIZE) -> Image.Image:
    """Similarity-aligned square face crop."""
    import cv2

    matrix, _ = cv2.estimateAffinePartial2D(
        np.asarray(landmarks, np.float32), template(size), method=cv2.LMEDS
    )
    if matrix is None:
        # Degenerate landmarks: fall back to a square crop around them.
        cx, cy = landmarks.mean(axis=0)
        half = max(16.0, float(np.ptp(landmarks[:, 0])) * 1.6)
        box = (int(cx - half), int(cy - half), int(cx + half), int(cy + half))
        return img.crop(box).resize((size, size), Image.Resampling.BICUBIC)
    arr = cv2.warpAffine(
        np.asarray(img.convert("RGB")),
        matrix,
        (size, size),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    return Image.fromarray(arr)


def track_crops(frames: Sequence[Image.Image], track: Track) -> list[Image.Image]:
    return [align(frames[b.frame], b.landmarks) for b in track.boxes]


def aggregate_track(features: np.ndarray) -> np.ndarray:
    """Mean and standard deviation of a track's crop features."""
    f = np.asarray(features, np.float32)
    return np.concatenate([f.mean(axis=0), f.std(axis=0)]).astype(np.float32)


def detect_tracks(
    detector: FaceDetector, frames: Sequence[Image.Image], times: Sequence[float]
) -> list[Track]:
    pairs = enumerate(zip(frames, times, strict=True))
    per_frame = [detector.detect(img, i, t) for i, (img, t) in pairs]
    return main_tracks(track_faces(per_frame), len(frames))
