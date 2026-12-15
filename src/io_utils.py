import cv2
import numpy as np
from typing import Optional


class VideoLoader:
    """Video reader
    Automatically reads frames from a video file,
    and extracts bounding boxes, fps and number of frames.

    If file not found, a ValueError is raised.

    Atributes:
        video_path (str): path to video file
        cap (cv2.VideoCapture): video capture object
        fps (float): frames per second
        n_frames (int): number of frames
        width (int): width of frames
        height (int): height of frames
    """
    def __init__(self, video_path: str):
        self.video_path = video_path
        self.cap = cv2.VideoCapture(video_path)

        if not self.cap.isOpened():
            raise ValueError('Could not open video file')

        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.n_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def read_frame(self) -> Optional[np.ndarray]:
        ret, frame = self.cap.read()
        return frame if ret else None

    def release(self) -> None:
        if self.cap.isOpened():
            self.cap.release()

    def __enter__(self) -> "VideoLoader":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()

