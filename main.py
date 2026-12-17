import argparse
import cv2
import numpy as np
import time

from pathlib import Path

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

def save_photo_command(video_dir: str, output_path: str, frame_idx: int) -> None:
    """Save a frame from a video as photo by its index"""
    with VideoLoader(video_dir) as loader:
        save_path = loader.save_frame(frame_idx=frame_idx, output_path=output_path)
        print(f"Frame {frame_idx} saved into: {save_path}")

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
        min_neighbors: int = 7,
        min_size: tuple[int, int] = (60, 60),
        upsample: int = 1,
        use_equalize: bool = True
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
        scale_factor: float = 1.08,
        min_neighbors: int = 5,
        min_size: tuple[int, int] = (40, 40),
        upsample: int = 1,
        use_equalize: bool = True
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
        detect_scale=0.5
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
    detector_type: str = "haar",
    cascade_path: str | None = None,
    tracker_type: str = "kcf",
    detect_interval: int = 10,
    descriptors_dir: str = "data/train_data/descriptors",
    method: str = "hog",
    threshold: float = 0.6,
    output_path: str | None = None,
    show: bool = True,
    scale_factor: float = 1.08,
    min_neighbors: int = 5,
    min_size: tuple[int, int] = (40, 40),
    upsample: int = 1,
    use_equalize: bool = True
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
        descriptors_dir=descriptors_dir, threshold=threshold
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
    detector_type: str = "haar",
    cascade_path: str | None = None,
    tracker_type: str = "kcf",
    detect_interval: int = 10,
    descriptors_dir: str = "data/train_data/descriptors",
    method: str = "hog",
    threshold: float = 12,
    iou_threshold: float = 0.6,
    output_path: str | None = None,
    scale_factor: float = 1.08,
    min_neighbors: int = 5,
    min_size: tuple[int, int] = (40, 40),
    upsample: int = 1,
    use_equalize: bool = True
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
        detect_scale=0.5,
    )

    extractor = FeatureExtractor(method=method)
    recognizer = KNNFaceRecognizer.from_directory(
        descriptors_dir=descriptors_dir, threshold=threshold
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
Назначение:
    Приложение выполняет детекцию, трекинг и распознавание лиц в видео
    с использованием традиционных алгоритмов (Haar/LBP/Dlib, KCF/TLD/CSRT,
    HOG/SIFT + k-NN) и протокола open-set ("unknown").

Пайплайн выполнения:
    1. Подготовка train-набора (>= 10 субъектов, >= 10 статичных фото на каждого):
        data/train_data/<subject_id>/...
    2. Нарезка/склейка тестовых видео (>= 100 кадров, 40% видео с несколькими лицами):
        python main.py stitch -v1 video1.mp4 -v2 video2.mp4 -o data/test_data/stitched.mp4
    3. Ручная аннотация (ровно 10 случайных кадров ВСЕГО по всем видео):
        python main.py annotate -d data/test_data/videos -o data/annotations.txt -n 10
        Формат строки: video_name;x;y;w;h;person_name;frame_idx
    4. Сохранение дескрипторов субъектов в txt:
        python main.py extract -d data/train_data -a data/train_annotations.txt \
            -o data/train_data/descriptors -m hog
        (или без -a, если извлечение идёт по структуре статичных фото)
    5. Трекинг (минимум 3 конфигурации: например kcf, tld, csrt):
        python main.py track -v data/test_data/1.mp4 -d haar -t kcf -i 10 -o reports/track_kcf.mp4
        python main.py track -v data/test_data/1.mp4 -d lbp  -t tld -i 10 -o reports/track_tld.mp4
        python main.py track -v data/test_data/1.mp4 -d dlib -t csrt -i 10 -o reports/track_csrt.mp4
    6. Распознавание + open-set ("unknown"):
        python main.py recognize -v data/test_data/1.mp4 -d haar -t kcf -i 10 \
            --descriptors data/train_data/descriptors -m hog --threshold 0.6 \
            -o reports/recognize.mp4
    7. Оценка качества (TPR, FNR, FPR, IoU, accuracy для open-set):
        python main.py evaluate -a data/annotations.txt ...
    8. Просмотр статистики видео:
        python main.py read -v data/test_data/1.mp4

Примечания:
    - Детекция запускается раз в 10 кадров, между детекциями работает трекер.
    - Для "unknown" расстояние до ближайшего соседа в KNN д.б. больше --threshold.
    - Для пакетного прогона без GUI используйте флаг --no-display (после добавления).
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
    annotate_parser.add_argument("-n", "--num_samples", type=int, default=10,
                                 help="number of videos to annotate")

    # Save foto from the video command
    save_photo_parser = subparsers.add_parser("save_photo", help="Saves photo from video frame by index")
    save_photo_parser.add_argument("-v", "--video", type=str, required=True, help="video path")
    save_photo_parser.add_argument("-o", "--output", type=str,
                                  default=None, help="output path")
    save_photo_parser.add_argument("-f", "--frame", type=int, required=True, help="Index of frame to save")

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
    rec_parser.add_argument("-th", "--threshold", type=float, default=0.6, help="KNN distance threshold")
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
    eval_parser.add_argument("-th", "--threshold", type=float, default=0.6, help="KNN distance threshold")
    eval_parser.add_argument("--iou", type=float, default=0.6, help="IoU threshold")
    eval_parser.add_argument("-o", "--output", type=str,
                             default="reports/metrics.json", help="output json file")

    # Common arguments for track_parser, rec_parser and eval_parser
    for p in (track_parser, rec_parser, eval_parser):
        p.add_argument("-d", "--detector", type=str, choices=["haar", "lbp", "dlib"],
                                  default="haar", help="Detector type (default: haar)")
        p.add_argument("-c", "--cascade", type=str,
                                  default=None, help="Path to cascade model (required for lbp)")
        p.add_argument("-t", "--tracker", type=str, choices=["kcf", "csrt", "tld", "mosse"],
                                  default="kcf", help="Tracker type (default: kcf)")
        p.add_argument("-i", "--interval", type=int, default=10,
                                  help="Interval between frames for detection")
        p.add_argument("--scale_factor", type=float, default=1.05, help="Scale factor for Haar/LBP")
        p.add_argument("--min_neighbors", type=int, default=7, help="Min neighbors for Haar/LBP")
        p.add_argument("--min_size", type=int, nargs=2, default=(60, 60), help="Min face size (w, h)")
        p.add_argument("--upsample", type=int, default=1, help="Upsampling factor for Dlib")
        p.add_argument("--no_equalize", action="store_false",
                                dest="display", help="Do not use equalize for Haar/LBP")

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
            if args.output is None:
                video_name = Path(args.video).stem
                output_path = f"data/train_data/{video_name}_frame_{args.frame}.png"
                Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            else:
                output_path = args.output
                Path(output_path).parent.mkdir(parents=True, exist_ok=True)

            save_photo_command(args.video, output_path, args.frame)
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
                show=args.display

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
                show=args.display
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
            )

    except (ValueError, RuntimeError) as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()