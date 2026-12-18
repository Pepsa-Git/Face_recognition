import argparse
import cv2
import numpy as np
import time
import os

from pathlib import Path
from collections import defaultdict
from cv2.linemod import Detector

from src.evaluation import QualityEvaluator
from src.io_utils import VideoLoader
from src.video_stitcher import VideoStitcher
from src.annotation import FaceAnnotator
from src.feature_extraction import FeatureExtractor
from src.face_detecting import BaseFaceDetector, CascadeFaceDetector, DlibFaceDetector
from src.face_tracking import DetectionBasedTracker
from src.recognition import KNNFaceRecognizer


MODELS_DIR = Path(__file__).resolve().parent / "models"

def read_all_frames(loader: VideoLoader) -> np.ndarray:
    frames = []
    while True:
        frame = loader.read_frame()
        if frame is None:
            break
        frames.append(frame)
    return np.array(frames)

def read_command(video_path: str) -> None:
    """Video reading function from command line"""
    with VideoLoader(video_path) as loader:
        print("Video captured")
        print(f"Image height: {loader.height}, Image width: {loader.width}, "
              f"FPS: {loader.fps}, total frames: {loader.n_frames}.\n")

        frame_count = 0
        while True:
            frame = loader.read_frame()
            if frame is None:
                break

            frame_count += 1

            cv2.imshow("Frame", frame)
            if cv2.waitKey(25) & 0xFF == ord('q'):
                break

        cv2.destroyAllWindows()
        print(f"Video processed, frame count: {frame_count}")

def stitch_command(video1_path: str, video2_path: str, output_path: str) -> None:
    """Stitch two video files"""
    with VideoLoader(video1_path) as loader1, VideoLoader(video2_path) as loader2:
        print(f"Video 1: picture size - {loader1.width}x{loader1.height},"
              f"FPS: {loader1.fps}, total frames: {loader1.n_frames}.")
        print(f"Video 2: picture size - {loader2.width}x{loader2.height},"
              f"FPS: {loader2.fps}, total frames: {loader2.n_frames}.")

        frames_left = read_all_frames(loader1)
        frames_right = read_all_frames(loader2)

        left_size = (loader1.width, loader1.height)
        right_size = (loader2.width, loader2.height)
        target_fps = loader1.fps

    with VideoStitcher(output_path=output_path, fps=target_fps, left_size=left_size, right_size=right_size) as stitcher:
        written = stitcher.stitch_horizontal(frames_left, frames_right)
        print(f"Videos stitched successfully and saved into: {output_path}")

def annotate_command(video_dir: str, output_path: str, num_samples: int = 10) -> None:
    """Annotate faces from random frames in a video directory"""
    annotator = FaceAnnotator(video_dir=video_dir, output_txt=output_path, num_samples=num_samples)
    annotator.annotate()
    print(f"Annotation saved into: {output_path}")

def save_photo_command(video_dir: str, annotations_path: str, output_dir: str) -> None:
    """Save a frame from a video as photo by its index"""
    tasks = defaultdict(list)

    with open(annotations_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(";")
            video_name = parts[0].strip()
            frame_idx = int(parts[-1].strip())
            tasks[video_name].append(frame_idx)

    os.makedirs(output_dir, exist_ok=True)
    saved_count = 0

    for video_name, frame_indices in sorted(tasks.items()):
        video_path = os.path.join(video_dir, video_name)

        if not(os.path.exists(video_path)):
            print(f"Video {video_name} not found, skipping")
            continue

        video_stem = Path(video_name).stem

        with VideoLoader(video_path) as loader:
            for frame_idx in frame_indices:
                out_file = os.path.join(output_dir, f"{video_stem}_frame_{frame_idx}.png")
                try:
                    save_path = loader.save_frame(frame_idx=frame_idx, output_path=out_file)
                    print(f"Saved frame {frame_idx} to {save_path}")
                    saved_count += 1
                except IndexError as e:
                    print(f"Frame {frame_idx} not found, skipping, error: {e}")

    print(f"Saved {saved_count} frames into {output_dir}")

def extract_command(input_dir: str, annotations_path: str,
                    output_dir: str, method: str = 'hog') -> None:
    """Extract face descriptors from a photo to txt files"""
    extractor = FeatureExtractor(method=method)
    extractor.process_dir(input_dir=input_dir, annotations_path=annotations_path, output_dir=output_dir)
    print(f"Feature extraction saved into: {output_dir}")

def _build_detector(
        detector_type: str,
        cascade_path: str | None,
        scale_factor: float = 1.05,
        min_neighbors: int = 8,
        min_size: tuple[int, int] = (80, 80),
        upsample: int = 1,
        use_equalize: bool = False
) -> BaseFaceDetector:
    """Build a face detector based on detector type"""
    det = detector_type.lower()
    if det == "haar":
        path = cascade_path or (MODELS_DIR / "haarcascades" / "haarcascade_frontalface_alt2.xml")
        return CascadeFaceDetector(
            cascade_path=path,
            scale_factor=scale_factor,
            min_neighbors=min_neighbors,
            min_size=min_size,
            use_equalize=use_equalize
        )
    elif det == "lbp":
        path = cascade_path or (MODELS_DIR / "lbpcascades" / "lbpcascade_frontalface_improved.xml")
        if not path.exists():
            raise FileNotFoundError(f"{path} is not a valid path")

        return CascadeFaceDetector(
            cascade_path=path,
            scale_factor=scale_factor,
            min_neighbors=min_neighbors,
            min_size=min_size,
            use_equalize=use_equalize
        )
    elif det == "dlib":
        return DlibFaceDetector(upsample_num_times=upsample, use_equalize=True)
    else:
        raise ValueError(f"Unknown detector type: {detector_type}")

def track_command(
        video_path: str,
        detector_type: str = 'haar',
        cascade_path: str | None = None,
        tracker_type: str = 'kcf',
        detect_interval: int = 10,
        output_path: str | None = None,
        show: bool = True,
        scale_factor: float = 1.1,
        min_neighbors: int = 6,
        min_size: tuple[int, int] = (50, 50),
        upsample: int = 1,
        use_equalize: bool = False
) -> None:
    """Detect and track faces from a video file, using DetectionBasedTracker"""
    detector = _build_detector(
        detector_type=detector_type,
        cascade_path=cascade_path,
        scale_factor=scale_factor,
        min_neighbors=min_neighbors,
        min_size=min_size,
        upsample=upsample,
        use_equalize=use_equalize
    )
    tracker = DetectionBasedTracker(
        detector=detector,
        tracker_type=tracker_type,
        detect_interval=detect_interval,
        detect_scale=0.75
    )

    with VideoLoader(video_path) as loader:
        writer = None
        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            fps_in = loader.fps if loader.fps > 0 else 30.0
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(output_path, fourcc, fps_in, (loader.width, loader.height))
            if not writer.isOpened():
                raise RuntimeError(f"Failed to open output video file: {output_path}")

        prev_time = time.perf_counter()

        try:
            while True:
                frame = loader.read_frame()
                if frame is None:
                    break

                tracked_faces = tracker.update(frame)

                curr_time = time.perf_counter()
                fps = 1.0 / max(curr_time - prev_time, 1e-6)
                prev_time = curr_time

                if tracked_faces:
                    for face_id, (x, y, w, h) in tracked_faces.items():
                        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
                        cv2.putText(
                            frame,
                            f"ID: {face_id}",
                            (x, max(20, y - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 0, 255),
                            2
                        )
                    label = (f"{detector_type.upper()}+{tracker_type.upper()} "
                             f"| Faces: {len(tracked_faces)} | FPS: {fps:.1f}")
                else:
                    label = f"Searching... | FPS: {fps:.1f}"

                cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                if writer:
                    writer.write(frame)

                if show:
                    cv2.imshow("Face tracking", frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break

        finally:
            if writer:
                writer.release()
            cv2.destroyAllWindows()

    if output_path:
        print(f"Tracking saved into: {output_path}")

def recognize_command(
    video_path: str,
    detector_type: str = "dlib",
    cascade_path: str | None = None,
    tracker_type: str = "mosse",
    detect_interval: int = 10,
    descriptors_dir: str = "data/train_data/descriptors",
    method: str = "hog",
    threshold: float = 1.25,
    output_path: str | None = None,
    show: bool = True,
    scale_factor: float = 1.05,
    min_neighbors: int = 8,
    min_size: tuple[int, int] = (80, 80),
    upsample: int = 1,
    use_equalize: bool = False,
    ratio_threshold: float = 0.95
) -> None:
    """Detect, track and recognize faces from a video file."""
    detector = _build_detector(
        detector_type=detector_type,
        cascade_path=cascade_path,
        scale_factor=scale_factor,
        min_neighbors=min_neighbors,
        min_size=min_size,
        upsample=upsample,
        use_equalize=use_equalize
    )
    tracker = DetectionBasedTracker(
        detector=detector,
        tracker_type=tracker_type,
        detect_interval=detect_interval,
        detect_scale=0.5,
    )

    extractor = FeatureExtractor(method=method)
    recognizer = KNNFaceRecognizer.from_directory(
        descriptors_dir=descriptors_dir,
        threshold=threshold,
        ratio_threshold=ratio_threshold
    )

    recognized_cache: dict[int, str] = {}

    with VideoLoader(video_path) as loader:
        writer = None
        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            fps_in = loader.fps if loader.fps > 0 else 30.0
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(output_path, fourcc, fps_in, (loader.width, loader.height))
            if not writer.isOpened():
                raise RuntimeError(f"Failed to open output video file: {output_path}")

        prev_time = time.perf_counter()

        try:
            while True:
                frame = loader.read_frame()
                if frame is None:
                    break

                tracked_faces = tracker.update(frame)

                curr_time = time.perf_counter()
                fps = 1.0 / max(curr_time - prev_time, 1e-6)
                prev_time = curr_time

                if tracked_faces:
                    for track_id, (x, y, w, h) in tracked_faces.items():
                        if track_id not in recognized_cache:
                            try:
                                face_crop = FeatureExtractor.crop_face(frame, x, y, w, h)
                                query_vec = extractor.extract(face_crop)
                                recognized_cache[track_id] = recognizer.predict(query_vec)
                            except ValueError:
                                recognized_cache[track_id] = "unknown"

                        person_label = recognized_cache.get(track_id, "unknown")

                        color = (0, 255, 0) if person_label != "unknown" else (0, 0, 255)
                        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                        cv2.putText(
                            frame,
                            f"ID: {person_label}",
                            (x, max(20, y - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            color,
                            2,
                        )

                    label = (
                        f"{detector_type.upper()}+{tracker_type.upper()} | Faces:"
                        f" {len(tracked_faces)} | FPS: {fps:.1f}"
                    )
                else:
                    label = f"Searching... | FPS: {fps:.1f}"

                cv2.putText(
                    frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
                )

                if writer:
                    writer.write(frame)

                if show:
                    cv2.imshow("Face recognition", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

        finally:
            if writer:
                writer.release()
            cv2.destroyAllWindows()

        if output_path:
            print(f"Recognition saved into: {output_path}")

def evaluate_command(
    video_dir: str,
    annotations_path: str,
    detector_type: str = "dlib",
    cascade_path: str | None = None,
    tracker_type: str = "mosse",
    detect_interval: int = 10,
    descriptors_dir: str = "data/train_data/descriptors",
    method: str = "hog",
    threshold: float = 1.25,
    iou_threshold: float = 0.5,
    output_path: str | None = None,
    scale_factor: float = 1.05,
    min_neighbors: int = 8,
    min_size: tuple[int, int] = (80, 80),
    upsample: int = 1,
    use_equalize: bool = False,
    ratio_threshold: float = 0.95
) -> None:
    """Evaluate a face recognition and tracking with the quality metrics calculation"""
    detector = _build_detector(
        detector_type=detector_type,
        cascade_path=cascade_path,
        scale_factor=scale_factor,
        min_neighbors=min_neighbors,
        min_size=min_size,
        upsample=upsample,
        use_equalize=use_equalize
    )
    tracker = DetectionBasedTracker(
        detector=detector,
        tracker_type=tracker_type,
        detect_interval=detect_interval,
        detect_scale=0.75,
    )

    extractor = FeatureExtractor(method=method)
    recognizer = KNNFaceRecognizer.from_directory(
        descriptors_dir=descriptors_dir,
        threshold=threshold,
        ratio_threshold=ratio_threshold
    )

    evaluator = QualityEvaluator(
        iou_threshold=iou_threshold,
        track_iou_threshold=0.3
    )

    evaluator.evaluate(
        video_dir=video_dir,
        annotations_path=annotations_path,
        detector=detector,
        tracker_type=tracker_type,
        detect_interval=detect_interval,
        extractor=extractor,
        recognizer=recognizer,
        output_json_path=output_path,
        verbose=True
    )

def print_guide() -> None:
    """Print detailed application usage instructions."""
    guide = """
=======================================================================================
FACE DETECTION, TRACKING & RECOGNITION APPLICATION (OpenCV/Dlib)
=======================================================================================
Usage: python main.py <command> [options]

Workflow: stitch -> annotate -> save_photo -> extract -> track/recognize -> evaluate

Commands:
  guide / instruction          Show this help
  read -v <video|0>            Print video stats and play video (q to exit)
  stitch -v1 <v1> -v2 <v2> [-o out.mp4]
                               Stitch 2 videos horizontally (multi-face test)
  annotate -d <dir> [-o ann.txt] [-n 10]
                               Pick N random frames, select face ROI by mouse, save anns
  save_photo -v <video> -f <idx> [-o out.png]
                               Save specific frame as image
  extract -d <img_dir> [-a ann.txt] [-o descriptors_dir] [-m hog]
                               Extract face descriptors and save per-person txt
  track -v <video|0> [-o out.mp4] [-nd]
                               Detect every N frames + track faces
  recognize -v <video|0> [--descriptors dir] [-th 1.25] [-r 0.95] [-o out.mp4] [-nd]
                               Detect, track and recognize faces ("unknown" for open-set)
  evaluate --dir <dir> -a <ann.txt> [--descriptors dir] [-th 1.25] [-r 0.95] [--iou 0.5] [-o metrics.json] [-nd]
                               Compute detection/tracking & open-set recognition metrics

Common options (track/recognize/evaluate):
  -d, --detector {haar,lbp,dlib}        Face detector (default: haar)
  -c, --cascade <xml>                   Custom cascade path for Haar/LBP
  -t, --tracker {kcf,csrt,tld,mosse}    Tracker (default: kcf)
  -i, --interval <N>                    Detection interval in frames (default: 10)
  -nd, --no-display                     Disable GUI window
  --scale-factor, --min-neighbors, --min-size W H,
  --upsample, --no-equalize             Detector hyperparameters
  -th, --threshold <float>              kNN distance threshold (default: 1.25/1.90)
  -r, --ratio <float>                   kNN ratio threshold best/second (default: 0.80–0.95)
  -m, --method hog                      Feature extraction method
  -o, --output <path>                   Output video / descriptors / JSON path
=======================================================================================
"""
    print(guide)

def main():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="mode", required=True, help="mode")

    # App guide
    guide = subparsers.add_parser("guide", aliases=["guide", "instructions", "help_APP"], help="guide mode")

    # Read video command
    read_parser = subparsers.add_parser("read", help="Read video file, get statistics")
    read_parser.add_argument("-v", "--video", type=str, required=True, help="video path")

    # Stitch videos command
    stitch_parser = subparsers.add_parser("stitch", help="Stitch two video files")
    stitch_parser.add_argument("-v1", "--video1", type=str, required=True, help="video path1")
    stitch_parser.add_argument("-v2", "--video2", type=str, required=True, help="video path2")
    stitch_parser.add_argument("-o", "--output",
                               default="recordings/output/stitched.mp4", help="output path")

    # Make annotations command
    annotate_parser = subparsers.add_parser("annotate",
                                            help="Annotate faces from random frames in a video directory")
    annotate_parser.add_argument("-d", "--dir", type=str, required=True, help="Directory with videos")
    annotate_parser.add_argument("-o", "--output", type=str,
                                 default="data/annotations.txt", help="output txt path")
    annotate_parser.add_argument("-n", "--num_samples", type=int, default=20,
                                 help="number of videos to annotate")

    # Save foto from the video command
    save_photo_parser = subparsers.add_parser("save_photo", help="Saves photo from video frame by index")
    save_photo_parser.add_argument("-d", "--dir", type=str, required=True, help="Directory with videos")
    save_photo_parser.add_argument("-a", "--annotations", type=str, required=True,
                                   help="Path to annotations file")
    save_photo_parser.add_argument("-o", "--output", type=str,
                                   default="data/train_data", help="output path")

    # Extract descriptors from the photos
    extract_parser = subparsers.add_parser("extract",
                                           help="Extract averaged descriptors per ID from the directory")
    extract_parser.add_argument("-d", "--dir", type=str, required=True, help="Directory with images")
    extract_parser.add_argument("-a", "--annotations", type=str, required=True,
                                help="Path to annotations file")
    extract_parser.add_argument("-o", "--output",
                               default="data/train_data/descriptors", help="output path for txt files")
    extract_parser.add_argument("-m", "--method", type=str, default="hog", help="Feature extraction method")

    # Trackin faces on the video command
    track_parser = subparsers.add_parser("track", help="Track faces on the video or webcam")
    track_parser.add_argument("-v", "--video", type=str, default="0",
                              help="Video path or camera id (default: 0)")
    track_parser.add_argument("-o", "--output", type=str, default=None,
                              help="Output video path (optional)")
    track_parser.add_argument("-nd", "--no_display", action="store_false",
                              dest="display", help="Do not display detection results")

    # Trackin faces on the video with recognizing command
    rec_parser = subparsers.add_parser("recognize", help="Detect, track and recognize faces")
    rec_parser.add_argument("-v", "--video", type=str, default="0",
                            help="Video path or camera id (default: 0)")
    rec_parser.add_argument("--descriptors", type=str,
                            default="data/train_data/descriptors", help="Path to descriptors dir")
    rec_parser.add_argument("-m", "--method", type=str, default="hog", help="Feature extraction method")
    rec_parser.add_argument("-th", "--threshold", type=float, default=1.25, help="KNN distance threshold")
    rec_parser.add_argument("-r", "--ratio", type=float, default=0.95, help="KNN ratio threshold")
    rec_parser.add_argument("-o", "--output", type=str, default=None,
                            help="Output video path (optional)")
    rec_parser.add_argument("-nd", "--no_display", action="store_false",
                            dest="display", help="Do not display detection results")

    # Trackin faces on the video with recognizing and quality metrics evaluation command
    eval_parser = subparsers.add_parser("evaluate",
                                        help="Detect, track, recognize faces and evaluate face recognition metrics")
    eval_parser.add_argument("--dir", dest="video_dir", type=str, required=True,
                             help="Directory with videos")
    eval_parser.add_argument("-a", "--annotations", type=str, required=True,
                             help="Path to annotations file")
    eval_parser.add_argument("--descriptors", type=str,
                             default="data/train_data/descriptors", help="Path to descriptors dir")
    eval_parser.add_argument("-m", "--method", type=str, default="hog", help="Feature extraction method")
    eval_parser.add_argument("-th", "--threshold", type=float, default=1.25, help="KNN distance threshold")
    eval_parser.add_argument("-r", "--ratio", type=float, default=0.95, help="KNN ratio threshold")
    eval_parser.add_argument("--iou", type=float, default=0.5, help="IoU threshold")
    eval_parser.add_argument("-o", "--output", type=str,
                             default="reports/metrics.json", help="output json file")

    # Common arguments for track_parser, rec_parser and eval_parser
    for p in (track_parser, rec_parser, eval_parser):
        p.add_argument("-d", "--detector", type=str, choices=["haar", "lbp", "dlib"],
                                  default="dlib", help="Detector type (default: haar)")
        p.add_argument("-c", "--cascade", type=str,
                                  default=None, help="Path to cascade model (required for lbp)")
        p.add_argument("-t", "--tracker", type=str, choices=["kcf", "csrt", "tld", "mosse"],
                                  default="mosse", help="Tracker type (default: kcf)")
        p.add_argument("-i", "--interval", type=int, default=10,
                                  help="Interval between frames for detection")
        p.add_argument("--scale_factor", type=float, default=1.05, help="Scale factor for Haar/LBP")
        p.add_argument("--min_neighbors", type=int, default=8, help="Min neighbors for Haar/LBP")
        p.add_argument("--min_size", type=int, nargs=2, default=(80, 80), help="Min face size (w, h)")
        p.add_argument("--upsample", type=int, default=1, help="Upsampling factor for Dlib")
        p.add_argument("--no_equalize", action="store_false",
                                  dest="use_equalize", default=True, help="Do not use equalization for Haar/LBP")

    args = parser.parse_args()

    try:
        if args.mode in ["guide", "instructions", "help_APP"]:
            print_guide()
            return

        if args.mode == "read":
            read_command(args.video)
        elif args.mode == "stitch":
            stitch_command(args.video1, args.video2, args.output)
        elif args.mode == "annotate":
            annotate_command(args.dir, args.output, args.num_samples)
        elif args.mode == "save_photo":
            save_photo_command(args.dir, args.annotations, args.output)
        elif args.mode == "extract":
            extract_command(args.dir, args.annotations, args.output, args.method)
        elif args.mode == "track":
            track_command(
                video_path=args.video,
                detector_type=args.detector,
                cascade_path=args.cascade,
                tracker_type=args.tracker,
                detect_interval=args.interval,
                output_path=args.output,
                show=args.display,
                use_equalize=args.use_equalize,
                scale_factor=args.scale_factor,
                min_neighbors=args.min_neighbors,
                min_size=args.min_size,
                upsample=args.upsample
            )
        elif args.mode == "recognize":
            recognize_command(
                video_path=args.video,
                detector_type=args.detector,
                cascade_path=args.cascade,
                tracker_type=args.tracker,
                detect_interval=args.interval,
                descriptors_dir=args.descriptors,
                method=args.method,
                threshold=args.threshold,
                output_path=args.output,
                show=args.display,
                ratio_threshold=args.ratio,
                use_equalize=args.use_equalize,
                scale_factor=args.scale_factor,
                min_neighbors=args.min_neighbors,
                min_size=args.min_size,
                upsample=args.upsample
            )
        elif args.mode == "evaluate":
            evaluate_command(
                video_dir=args.video_dir,
                annotations_path=args.annotations,
                detector_type=args.detector,
                cascade_path=args.cascade,
                tracker_type=args.tracker,
                detect_interval=args.interval,
                descriptors_dir=args.descriptors,
                method=args.method,
                threshold=args.threshold,
                iou_threshold=args.iou,
                output_path=args.output,
                ratio_threshold=args.ratio,
                use_equalize=args.use_equalize,
                scale_factor=args.scale_factor,
                min_neighbors=args.min_neighbors,
                min_size=args.min_size,
                upsample=args.upsample
            )

    except (ValueError, RuntimeError) as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()