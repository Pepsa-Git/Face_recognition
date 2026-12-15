import cv2
import numpy as np

from pathlib import Path


class VideoStitcher:
    """Stitch two videos side-by-side and write them into new video file.

    Takes two video files and stitch them into one video file
    and saves it in output directory. Automatically normalizes
    frame size, color channels, data types.

    Args:
        output_path: path to output video file
        fps (float): frame per second
        left_size (tuple[int, int]): size of first frame
        right_size (tuple[int, int]): size of second frame
        codec (str, optional): video codec name, defaults to "mp4v
    """
    def __init__(self, output_path: str, fps: float, left_size: tuple[int, int],
                 right_size: tuple[int, int], codec: str = "mp4v") -> None:

        self.target_height = max(left_size[1], right_size[1])

        self.left_width = int(left_size[0] * (self.target_height / left_size[1]))
        self.right_width = int(right_size[0] * (self.target_height / right_size[1]))

        self.left_size = (self.left_width, self.target_height)
        self.right_size = (self.right_width, self.target_height)
        self._output_size = (self.left_size[0] + self.right_size[0], self.target_height)

        self._validate_params(fps, self._output_size, codec)
        self._output_path = Path(output_path)

        self._output_path.parent.mkdir(parents=True, exist_ok=True)

        fourcc = cv2.VideoWriter.fourcc(*codec)
        self._writer = cv2.VideoWriter(str(self._output_path), fourcc, fps, self._output_size)

        if not self._writer.isOpened():
            raise RuntimeError("Failed to open output video")

        self._is_closed = False

    @staticmethod
    def _validate_params(fps: float, frame_size: tuple[int, int], codec: str) -> None:
        if fps <= 0:
            raise ValueError("fps must be positive")

        if (len(frame_size) != 2 or frame_size[0] <= 0 or frame_size[1] <= 0):
            raise ValueError("There must be two parameters of size, "
                             "frame_size[0] and frame_size[1] must be positive")

        if len(codec) != 4:
            raise ValueError("Codec must contain 4 symbols")

    def _prepare_frame(self, frame: np.ndarray, target_size: tuple[int, int]) -> np.ndarray:
        if frame is None or frame.size == 0:
            raise ValueError("Empty frame")

        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        elif frame.ndim == 3 and frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

        if frame.dtype != np.uint8:
            frame = np.clip(frame, 0, 255).astype(np.uint8)

        return cv2.resize(frame, target_size, interpolation=cv2.INTER_AREA)

    def stitch_horizontal(self, frames_left: list, frames_right: list) -> int:
        if self._is_closed:
            raise RuntimeError("You tried to write in clossed VideoStitcher")

        written_frames = 0

        for left_raw, right_raw in zip(frames_left, frames_right):
            left = self._prepare_frame(left_raw, self.left_size)
            right = self._prepare_frame(right_raw, self.right_size)

            combined = np.hstack((left, right))
            self._writer.write(combined)
            written_frames += 1

        return written_frames

    def release(self) -> None:
        if not self._is_closed:
            self._writer.release()
            self._is_closed = True

    def __enter__(self) -> "VideoStitcher":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()

