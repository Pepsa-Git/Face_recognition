import cv2
import random
import os
from pathlib import Path

class FaceAnnotator:
    """Annotator for face recognition

    A tool for manual bounding-box annotation, in random video frames.

    Parameters:
        self._video_dir: Directory with all the video frames.
        self._output_txt: Text file for saving annotated video frames.
        self._num_samples: Number of frames to annotate.
    """
    def __init__(self, video_dir: str, output_txt: str, num_samples: int = 10):
        self._video_dir = Path(video_dir)
        self._output_txt = output_txt
        self._num_samples = num_samples

        self._video_paths = self._find_videos()

    def _find_videos(self) -> list[str]:
        # Finds all videos in dir
        if not self._video_dir.is_dir():
            raise ValueError(f"The directory {self._video_dir} does not exist")

        video_extensions = {".mp4", ".avi", ".mov", ".mkv"}
        videos = [
            str(p)
            for p in self._video_dir.iterdir()
            if p.is_file() and p.suffix.lower()
        ]

        if not videos:
            raise ValueError(f"The directory {self._video_dir} does not contain any videos")

        return videos

    def _extract_ids(self, video_path: str) -> list[str]:
        # Extracts person's ids from file name
        video_name = os.path.basename(video_path)
        ids_part = video_name.split(".")[0]
        return [person_id for person_id in ids_part.split("_") if person_id]

    def annotate(self):
        samples = random.sample(self._video_paths, min(self._num_samples, len(self._video_paths)))
        with open(self._output_txt, "a", encoding='utf-8') as f:
            for vp in samples:
                cap = cv2.VideoCapture(vp)
                n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

                # If video is broken
                if n <= 0:
                    cap.release()
                    continue

                frame_idx = random.randint(0, n-1)

                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap.read()
                cap.release()

                if not ret:
                    continue

                person_ids = self._extract_ids(vp)
                video_name = os.path.basename(vp)
                row_items = [video_name]
                annotated_count = 0

                for idx, person_id in enumerate(person_ids, start=1):
                    display_frame = frame.copy()
                    prompt_text = f"Select ID: {person_id} ({idx}/{len(person_ids)})"
                    cv2.putText(display_frame,
                                prompt_text,
                                (20, 40),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                1.0,
                                (0, 0, 255),
                                2
                                )

                    window_title = f"Select face for ID: {person_id}"

                    cv2.namedWindow(window_title, cv2.WINDOW_NORMAL)
                    roi = cv2.selectROI(window_title, display_frame, fromCenter=False, showCrosshair=True)
                    cv2.destroyWindow(window_title)

                    x, y, w, h = roi

                    if w == 0 or h == 0:
                        continue

                    row_items.extend([str(x), str(y), str(w), str(h), person_id])
                    annotated_count += 1

                if annotated_count >0:
                    row_items.append(str(frame_idx))
                    f.write(";".join(row_items) + "\n")

        cv2.destroyAllWindows()
