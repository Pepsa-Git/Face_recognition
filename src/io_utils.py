import os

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
    def __init__(self, video_path: str | int):
        self.video_path = video_path
        source = int(self.video_path) if isinstance(self.video_path, str) and video_path.isdigit() else self.video_path
        self.cap = cv2.VideoCapture(video_path)

        if not self.cap.isOpened():
            raise ValueError('Could not open video file')

        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.n_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def read_frame(self) -> Optional[np.ndarray]:
        """Reads the next frame from the video stream
        Returns:
            Decoded video frame as numpy array (BGR).
        """
        ret, frame = self.cap.read()
        return frame if ret else None

    def get_frame(self, frame_idx: int) -> Optional[np.ndarray]:
        """Get the frame from the video file by index"""
        if frame_idx < 0 or frame_idx >= self.n_frames:
            raise IndexError('Index out of range')

        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        return self.read_frame()

    def save_frame(self, frame_idx: int, output_path: str) -> str:
        """Save the frame from the video file by index"""
        frame = self.get_frame(frame_idx)
        if frame is None:
            raise IndexError('Index out of range')

        if not output_path.lower().endswith(('.jpg', '.jpeg', 'png')):
            output_path += '.png'

        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        cv2.imwrite(output_path, frame)
        return output_path

    def release(self) -> None:
        if self.cap.isOpened():
            self.cap.release()

    def __enter__(self) -> "VideoLoader":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()

