import cv2
import numpy as np

from abc import ABC, abstractmethod
from src.face_detecting import BaseFaceDetector, BBox


def compute_iou(box_a: BBox, box_b: BBox) -> float:
    """Вычисляет степень перекрытия (Intersection over Union) двух рамок (x, y, w, h)."""
    ax1, ay1, aw, ah = box_a
    bx1, by1, bw, bh = box_b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    if inter_area == 0:
        return 0.0

    union_area = (aw * ah) + (bw * bh) - inter_area
    return inter_area / max(union_area, 1e-6)

class BaseFaceTracker(ABC):
    """Base class for all trackers"""

    @abstractmethod
    def init(self, frame: np.ndarray, bbox: BBox) -> None:
        pass

    @abstractmethod
    def update(self, frame: np.ndarray) -> tuple[bool, BBox | None]:
        pass

class OpenCVFaceTracker(BaseFaceTracker):
    """Class for tracking using OpenCV library"""

    _TRACKER_MAP = {
        "csrt": ("TrackerCSRT_create",),
        "kcf": ("TrackerKCF_create",),
        "tld": ("TrackerTLD_create",),
        "mosse": ("TrackerMOSSE_create",)
    }

    def __init__(self, tracker_type: str = "kcf") -> None:
        self._tracker_type = tracker_type.lower()
        self._tracker = self._build_tracker()

    def _build_tracker(self):
        creators = self._TRACKER_MAP.get(self._tracker_type, self._TRACKER_MAP["kcf"])
        for name in creators:
            if hasattr(cv2, name):
                return getattr(cv2, name)()
            if hasattr(cv2, "legacy") and hasattr(cv2.legacy, name):
                return getattr(cv2.legacy, name)()
        raise RuntimeError(f"Tracker '{self._tracker_type}' is not supported by your OpenCV build.")

    def init(self, frame: np.ndarray, bbox: BBox) -> None:
        self._tracker = self._build_tracker()
        self._tracker.init(frame, bbox)

    def update(self, frame: np.ndarray) -> tuple[bool, BBox | None]:
        ok, box = self._tracker.update(frame)
        if not ok:
            return False, None
        x, y, w, h = box
        return True, (int(x), int(y), int(w), int(h))

class DetectionBasedTracker(BaseFaceTracker):
    """Hybrid tracker, combines Detector (once every N frames) and tracker."""

    def __init__(
        self,
        detector: BaseFaceDetector,
        tracker_type: str = "kcf",
        detect_interval: int = 10,
        detect_scale: float = 0.5,
        search_cooldown: int = 5,
        iou_threshold: float = 0.3
    ) -> None:
        self._detector = detector
        self._tracker_type = tracker_type
        self._detect_interval = detect_interval
        self._detect_scale = detect_scale
        self._search_cooldown = search_cooldown
        self._iou_threshold = iou_threshold
        self._trackers: dict[int, OpenCVFaceTracker] = {}
        self._last_boxes: dict[int, BBox] = {}
        self._next_id = 1
        self._frame_count = 0
        self._lost_frames = 0

    def init(self, frame: np.ndarray, bbox: BBox) -> None:
        self._tracker.init(frame, bbox)
        self._frame_count = 0
        self._lost_frames = 0
        self._is_initialized = True

    def _detect_scaled(self, frame: np.ndarray) -> list[bool, BBox | None]:
        if self._detect_scale == 1.0:
            return self._detector.detect(frame)

        small_frame = cv2.resize(frame, (0, 0), fx=self._detect_scale,
                                 fy=self._detect_scale, interpolation=cv2.INTER_LINEAR)

        faces = self._detector.detect(small_frame)
        inv = 1.0 / self._detect_scale
        return [(int(x * inv), int(y * inv), int(w * inv), int(h * inv)) for x, y, w, h in faces]

    def _is_valid_face_box(self, frame_shape: tuple, box: BBox) -> bool:
        x, y, w, h = box

        if w <= 0 or h <= 0:
            return False

        aspect = w / float(h)
        if not (0.65 <= aspect <= 1.45):
            return False

        frame_h, frame_w = frame_shape[:2]
        if (w * h) < 0.006 * frame_w * frame_h:
            return False
        if min(w, h) < 80:
            return False
        return True

    def _sync_with_detections(self, frame: np.ndarray, detections: list[BBox]) -> dict[int, BBox]:
        new_trackers: dict[int, OpenCVFaceTracker] = {}
        new_boxes: dict[int, BBox] = {}
        matched_ids: set[int] = set()

        for det_box in detections:
            if not self._is_valid_face_box(frame.shape, det_box):
                continue

            best_id = None
            best_iou = self._iou_threshold

            for face_id, tracked_box in self._last_boxes.items():
                if face_id in matched_ids:
                    continue
                iou = compute_iou(det_box, tracked_box)
                if iou >= best_iou:
                    best_iou = iou
                    best_id = face_id

            if best_id is not None:
                tracker = self._trackers[best_id]
                tracker.init(frame, det_box)
                new_trackers[best_id] = tracker
                new_boxes[best_id] = det_box
                matched_ids.add(best_id)
            else:
                tracker = OpenCVFaceTracker(self._tracker_type)
                tracker.init(frame, det_box)
                new_trackers[self._next_id] = tracker
                new_boxes[self._next_id] = det_box
                self._next_id += 1

        self._trackers = new_trackers
        self._last_boxes = new_boxes
        return new_boxes

    def update(self, frame: np.ndarray) -> dict[int, BBox]:
        self._frame_count += 1
        has_active = len(self._trackers) > 0

        if has_active and (self._frame_count % self._detect_interval) != 0:
            active_boxes: dict[int, BBox] = {}
            failed_ids: list[int] = []

            for face_id, tracker in self._trackers.items():
                ok, bbox = tracker.update(frame)
                if ok and bbox is not None:
                    active_boxes[face_id] = bbox
                else:
                    failed_ids.append(face_id)

            for fid in failed_ids:
                del self._trackers[fid]
                self._last_boxes.pop(fid, None)

            if active_boxes:
                self._last_boxes = active_boxes
                return active_boxes

        if not self._trackers:
            self._lost_frames += 1
            if (self._lost_frames - 1) % self._search_cooldown != 0:
                return {}

        detections = self._detect_scaled(frame)
        if not detections:
            self._trackers.clear()
            self._last_boxes.clear()
            return {}

        self._lost_frames = 0
        return self._sync_with_detections(frame, detections)
