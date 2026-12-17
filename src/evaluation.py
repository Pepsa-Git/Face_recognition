import csv
import json
import numpy as np

from src.io_utils import VideoLoader
from src.face_detecting import BBox, BaseFaceDetector
from src.face_tracking import DetectionBasedTracker, compute_iou
from src.feature_extraction import FeatureExtractor
from src.recognition import KNNFaceRecognizer
from collections import defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

@dataclass
class FrameAnnotation:
    video_name: str
    frame_idx: int
    bbox: BBox
    person_name: str

class QualityEvaluator:
    """Quality evaluator
    Evaluates:
        Detection + tracking: TP/FP/FN -> TPR, FNR, FPR (IoU matching).
        Recognition closed-set: accuracy on known subjects.
        Recognition open-set: TP/FN/FP/TN for 'unknown' -> TPR, FNR, FPR.
    """

    def __init__(
        self,
        iou_threshold: float = 0.5,
        track_iou_threshold: float = 0.3,
    ) -> None:
        self.iou_threshold = iou_threshold
        self.track_iou_threshold = track_iou_threshold

    @staticmethod
    def load_annotations(annotations_path: str) -> dict[tuple[str, int], list[FrameAnnotation]]:
        # Parce annotations from the file
        ann_path = Path(annotations_path)
        if not ann_path.is_file():
            raise FileNotFoundError(f"Annotations file not found: {annotations_path}")

        grouped: dict[tuple[str, int], list[FrameAnnotation]] = defaultdict(list)

        with ann_path.open("r", encoding="utf-8") as f:
            reader = csv.reader(f, delimiter=";")
            for row in reader:
                if not row or all(not cell.strip() for cell in row):
                    continue
                cleaned = [cell.strip().strip('"') for cell in row]
                if len(cleaned) < 7:
                    continue

                # Skip non-numeric rows (e.g., headers)
                try:
                    x, y, w, h = map(int, cleaned[1:5])
                    frame_idx = int(float(cleaned[6]))
                except ValueError:
                    continue

                video_name = Path(cleaned[0]).name
                person_name = cleaned[5]

                grouped[(video_name, frame_idx)].append(
                    FrameAnnotation(
                        video_name=video_name,
                        frame_idx=frame_idx,
                        bbox=(x, y, w, h),
                        person_name=person_name,
                    )
                )

        return grouped

    @staticmethod
    def match_boxes(
        pred_boxes: list[BBox],
        gt_boxes: list[BBox],
        iou_threshold: float = 0.5,
    ) -> tuple[list[tuple[int, int, float]], int, int, int]:
        """
        Matching by max IoU.
        Returns:
            matched_pairs: list of (pred_idx, gt_idx, iou)
            tp, fp, fn
        """
        matched_pairs: list[tuple[int, int, float]] = []
        used_gt: set[int] = set()
        used_pred: set[int] = set()

        # Sort candidate pairs by IoU descending
        candidates: list[tuple[float, int, int]] = []
        for pi, pb in enumerate(pred_boxes):
            for gi, gb in enumerate(gt_boxes):
                iou_val = compute_iou(pb, gb)
                if iou_val >= iou_threshold:
                    candidates.append((iou_val, pi, gi))

        candidates.sort(reverse=True)

        for iou_val, pi, gi in candidates:
            if pi in used_pred or gi in used_gt:
                continue
            used_pred.add(pi)
            used_gt.add(gi)
            matched_pairs.append((pi, gi, iou_val))

        tp = len(matched_pairs)
        fp = len(pred_boxes) - tp
        fn = len(gt_boxes) - tp
        return matched_pairs, tp, fp, fn

    def evaluate(
        self,
        video_dir: str,
        annotations_path: str,
        detector: BaseFaceDetector,
        tracker_type: str,
        detect_interval: int,
        extractor: FeatureExtractor,
        recognizer: KNNFaceRecognizer,
        output_json_path: str | None = None,
        verbose: bool = True,
    ) -> dict[str, Any]:
        grouped = self.load_annotations(annotations_path)
        if not grouped:
            raise RuntimeError("No valid annotations found")

        # Collect known subject IDs from recognizer
        known_names: set[str] = set()
        if hasattr(recognizer, "names") and recognizer.names is not None:
            known_names = {str(n) for n in recognizer.names}

        # Group by video name
        by_video: dict[str, list[FrameAnnotation]] = defaultdict(list)
        for (vname, _), anns in grouped.items():
            by_video[vname].extend(anns)

        # Accumulators
        det_tp = det_fp = det_fn = 0
        det_tn = 0

        rec_tp = rec_tn = rec_fp = rec_fn = 0
        known_total = 0
        known_correct = 0
        unknown_total = 0
        unknown_correct = 0

        video_dir_path = Path(video_dir)

        for video_name, ann_list in by_video.items():
            video_path = self._resolve_video_path(video_dir_path, video_name)
            if video_path is None:
                print(f"[Warning] Video not found for annotation: {video_name}")
                for a in ann_list:
                    det_fn += 1
                    if a.person_name in known_names and a.person_name.lower() != "unknown":
                        known_total += 1
                        rec_fn += 1
                    else:
                        unknown_total += 1
                continue

            max_frame = max(a.frame_idx for a in ann_list)
            frames_to_eval: dict[int, list[FrameAnnotation]] = defaultdict(list)

            for a in ann_list:
                frames_to_eval[a.frame_idx].append(a)

            tracker = DetectionBasedTracker(
                detector=detector,
                tracker_type=tracker_type,
                detect_interval=detect_interval,
                detect_scale=0.5,
                iou_threshold=self.track_iou_threshold,
            )

            with VideoLoader(str(video_path)) as loader:
                frame_idx = -1
                visited_frames = set()

                while True:
                    if frame_idx in frames_to_eval:
                        visited_frames.add(frame_idx)

                    frame = loader.read_frame()
                    if frame is None:
                        break
                    frame_idx += 1

                    tracked_faces = tracker.update(frame)
                    if frame_idx not in frames_to_eval:
                        if frame_idx >= max_frame:
                            break
                        continue

                    gt_anns = frames_to_eval[frame_idx]
                    gt_boxes = [a.bbox for a in gt_anns]

                    pred_items = list(tracked_faces.items())
                    pred_boxes = [box for _, box in pred_items]

                    matched_pairs, tp, fp, fn = self.match_boxes(
                        pred_boxes, gt_boxes, self.iou_threshold
                    )
                    det_tp += tp
                    det_fp += fp
                    det_fn += fn

                    for pi, gi, _ in matched_pairs:
                        pred_box = pred_boxes[pi]
                        gt_name = gt_anns[gi].person_name.strip()

                        try:
                            crop = FeatureExtractor.crop_face(frame, *pred_box)
                            query_vec = extractor.extract(crop)
                            pred_label = str(recognizer.predict(query_vec)).strip()
                        except Exception as e:
                            print(f"[Warning] Recognition failed on {video_name} frame {frame_idx}: {e}")
                            pred_label = "unknown"

                        is_known_gt = (gt_name in known_names) and (gt_name.lower() != "unknown")

                        if is_known_gt:
                            known_total += 1
                            if pred_label == gt_name:
                                known_correct += 1

                            if pred_label != "unknown":
                                rec_tp += 1
                            else:
                                rec_fn += 1
                        else:
                            unknown_total += 1
                            if pred_label == "unknown":
                                rec_tn += 1
                                unknown_correct += 1
                            else:
                                rec_fp += 1

                    if frame_idx >= max_frame:
                        break

                missing_frames = set(frames_to_eval.keys()) - visited_frames
                if missing_frames:
                    print(f"[Warning] {len(missing_frames)} frames missing from {video_name}")
                    for fr in missing_frames:
                        for a in frames_to_eval[fr]:
                            det_fn += 1
                            if a.person_name in known_names and a.person_name.lower() != "unknown":
                                known_total += 1
                                rec_fn += 1
                            else:
                                unknown_total += 1

        # Detection + tracking metrics
        det_tpr = det_tp / max(det_tp + det_fn, 1)
        det_fnr = det_fn / max(det_tp + det_fn, 1)
        # FPR = FP / (FP + TN). If TN not defined explicitly, also compute FDR = FP/(FP+TP)
        det_fpr = det_fp / max(det_fp + det_tn, 1) if (det_fp + det_tn) > 0 else 0.0
        det_fdr = det_fp / max(det_fp + det_tp, 1)

        # Recognition metrics
        closed_set_accuracy = known_correct / max(known_total, 1)
        open_set_accuracy = (rec_tp + rec_tn) / max(rec_tp + rec_fn + rec_fp + rec_tn, 1)
        rec_tpr = rec_tp / max(rec_tp + rec_fn, 1)
        rec_fnr = rec_fn / max(rec_tp + rec_fn, 1)
        rec_fpr = rec_fp / max(rec_fp + rec_tn, 1) if (rec_fp + rec_tn) > 0 else 0.0
        rec_tnr = rec_tn / max(rec_fp + rec_tn, 1) if (rec_fp + rec_tn) > 0 else 0.0

        result: dict[str, Any] = {
            "detection_tracking": {
                "TP": det_tp,
                "FP": det_fp,
                "FN": det_fn,
                "TN": det_tn,
                "TPR": round(det_tpr, 4),
                "FNR": round(det_fnr, 4),
                "FPR": round(det_fpr, 4),
                "FDR_FP_over_TP_plus_FP": round(det_fdr, 4),
                "iou_threshold": self.iou_threshold,
            },
            "recognition": {
                "known_total": known_total,
                "known_correct": known_correct,
                "closed_set_accuracy": round(closed_set_accuracy, 4),
                "unknown_total": unknown_total,
                "unknown_correct_as_unknown": unknown_correct,
                "open_set_TP": rec_tp,
                "open_set_FN": rec_fn,
                "open_set_FP": rec_fp,
                "open_set_TN": rec_tn,
                "open_set_TPR": round(rec_tpr, 4),
                "open_set_FNR": round(rec_fnr, 4),
                "open_set_FPR": round(rec_fpr, 4),
                "open_set_TNR": round(rec_tnr, 4),
                "open_set_accuracy": round(open_set_accuracy, 4),
            },
            "config": {
                "tracker_type": tracker_type,
                "detect_interval": detect_interval,
                "descriptor_method": extractor.method,
            },
        }

        if verbose:
            print(json.dumps(result, indent=2, ensure_ascii=False))

        if output_json_path:
            out_p = Path(output_json_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
            if verbose:
                print(f"Metrics saved into: {out_p}")

        return result

    @staticmethod
    def _resolve_video_path(video_dir: Path, video_name: str) -> Path | None:
        direct = video_dir / video_name
        if direct.is_file():
            return direct

        stem = Path(video_name).stem
        for p in video_dir.rglob("*"):
            if p.is_file() and (p.name == video_name or p.stem == stem):
                return p
        return None