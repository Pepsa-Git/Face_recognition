import argparse

import cv2
import numpy as np
from pathlib import Path

from src.io_utils import VideoLoader
from src.video_stitcher import VideoStitcher
from src.annotation import FaceAnnotator
from  src.feature_extraction import FeatureExtractor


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

def save_foto_command(video_dir: str, output_path: str, frame_idx: int) -> None:
    with VideoLoader(video_dir) as loader:
        save_path = loader.save_frame(frame_idx=frame_idx, output_path=output_path)
        print(f"Frame {frame_idx} saved into: {save_path}")

def extract_command(input_dir: str, annotations_path: str,
                    output_dir: str, method: str = 'hog') -> None:
    extractor = FeatureExtractor(method=method)
    extractor.process_dir(input_dir=input_dir, annotations_path=annotations_path, output_dir=output_dir)
    print(f"Feature extraction saved into: {output_dir}")

def main():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="mode", required=True, help="mode")

    read_parser = subparsers.add_parser("read", help="Read video file, get statistics")
    read_parser.add_argument("-v", "--video", type=str, required=True, help="video path")

    stitch_parser = subparsers.add_parser("stitch", help="Stitch two video files")
    stitch_parser.add_argument("-v1", "--video1", type=str, required=True, help="video path1")
    stitch_parser.add_argument("-v2", "--video2", type=str, required=True, help="video path2")
    stitch_parser.add_argument("-o", "--output",
                               default="recordings/output/stitched.mp4", help="output path")

    annotate_parser = subparsers.add_parser("annotate",
                                            help="Annotate faces from random frames in a video directory")
    annotate_parser.add_argument("-d", "--dir", type=str, required=True, help="Directory with videos")
    annotate_parser.add_argument("-o", "--output", type=str,
                                 default="data/annotations.txt", help="output txt path")
    annotate_parser.add_argument("-n", "--num_samples", type=int, default=10,
                                 help="number of videos to annotate")

    save_foto_parser = subparsers.add_parser("save_foto", help="Saves foto from video frame by index")
    save_foto_parser.add_argument("-v", "--video", type=str, required=True, help="video path")
    save_foto_parser.add_argument("-o", "--output", type=str,
                                  default=None, help="output path")
    save_foto_parser.add_argument("-f", "--frame", type=int, required=True, help="Index of frame to save")

    extract_parser = subparsers.add_parser("extract",
                                           help="Extract averaged descriptors per ID from the directory")
    extract_parser.add_argument("-d", "--dir", type=str, required=True, help="Directory with images")
    extract_parser.add_argument("-a", "--annotations", type=str, required=True,
                                help="Path to annotations file")
    extract_parser.add_argument("-o", "--output",
                               default="data/train_data/descriptors", help="output path for txt files")
    extract_parser.add_argument("-m", "--method", type=str, default="hog", help="Feature extraction method")

    args = parser.parse_args()

    try:
        if args.mode == "read":
            read_command(args.video)
        elif args.mode == "stitch":
            stitch_command(args.video1, args.video2, args.output)
        elif args.mode == "annotate":
            annotate_command(args.dir, args.output, args.num_samples)
        elif args.mode == "save_foto":
            if args.output is None:
                video_name = Path(args.video).stem
                output_path = f"data/train_data/{video_name}_frame_{args.frame}.png"
            else:
                output_path = args.output

            save_foto_command(args.video, output_path, args.frame)
        elif args.mode == "extract":
            extract_command(args.dir, args.annotations, args.output, args.method)

    except (ValueError, RuntimeError) as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()