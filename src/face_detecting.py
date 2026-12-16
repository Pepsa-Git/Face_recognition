import cv2
import numpy as np

from pathlib import Path
from abc import ABC, abstractmethod


try:
    import dlib
except ImportError:
    dlib = None

BBox = tuple[int, int, int, int]

_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

class BaseFaceDetector(ABC):
    """Base class for all face detectors"""

    @abstractmethod
    def detect(self, frame: np.ndarray) -> list[BBox]:
        """Returns a list of detected face coordinates (x, y, w, h)."""
        pass

    @staticmethod
    def _to_gray(frame: np.ndarray, equalize: bool = False) -> np.ndarray | None:
        if frame is None or frame.size == 0:
            return None
        if frame.ndim == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        elif frame.ndim == 4:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)
        else:
            gray = frame

        return _CLAHE.apply(gray) if equalize else gray

class CascadeFaceDetector(BaseFaceDetector):
    """Cascade based detector."""

    def __init__(
        self,
        cascade_path: str | Path,
        scale_factor: float = 1.08,
        min_neighbors: int = 5,
        min_size: tuple[int, int] = (30, 30),
        use_equalize: bool = True
    ) -> None:
        self._cascade = cv2.CascadeClassifier(str(cascade_path))
        if self._cascade.empty():
            raise FileNotFoundError(f"Cascade file not found: {cascade_path}")

        self._use_equalize = use_equalize
        self._params = {
            "scaleFactor": scale_factor,
            "minNeighbors": min_neighbors,
            "minSize": min_size,
        }

    def detect(self, frame: np.ndarray) -> list[BBox]:
        gray = self._to_gray(frame, self._use_equalize)
        if gray is None:
            return []

        faces = self._cascade.detectMultiScale(gray, **self._params)
        if len(faces) == 0:
            return []

        return [(int(x), int(y), int(w), int(h)) for x, y, w, h in faces]

class DlibFaceDetector(BaseFaceDetector):
    """Detector based on HOG + Linear SVM from dlib library."""

    def __init__(self, upsample_num_times: int = 0, use_equalize: bool = False) -> None:
        if dlib is None:
            raise ImportError("Library dlib is not installed. Install: pip install dlib")
        self._detector = dlib.get_frontal_face_detector()
        self._upsample = upsample_num_times
        self._use_equalize = use_equalize

    def detect(self, frame: np.ndarray) -> list[BBox]:
        gray = self._to_gray(frame, self._use_equalize)
        if gray is None:
            return []

        rects = self._detector(gray, self._upsample)
        bboxes: list[BBox] = []
        for rect in rects:
            x = max(0, rect.left())
            y = max(0, rect.top())
            w = rect.width()
            h = rect.height()
            bboxes.append((int(x), int(y), int(w), int(h)))
        return bboxes
