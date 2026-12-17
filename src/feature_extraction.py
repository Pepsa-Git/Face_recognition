import numpy as np
import cv2
import csv
import re

from collections import defaultdict
from pathlib import Path

from numpy.matrixlib.defmatrix import matrix


class FeatureExtractor:
    """Feature extraction class

    Extracts features from a photos and saves them in a txt file

    Attributes:
        self.method: method of feature extraction

    Methods:
        extract: extract features from a photo
        process_dir: process all the images in a directory
        save_descriptors: save descriptors to a txt file
    """
    def __init__(self, method: str = 'hog'):
        self.method = method
        if method == 'hog':
            self.hog = cv2.HOGDescriptor(_winSize=(128, 128),
                                         _blockSize=(16, 16),
                                         _blockStride=(8, 8),
                                         _cellSize=(8, 8),
                                         _nbins=9)
        else:
            self.hog = cv2.HOGDescriptor(_winSize=(128, 128),
                                         _blockSize=(16, 16),
                                         _blockStride=(8, 8),
                                         _cellSize=(8, 8),
                                         _nbins=9)

    def extract(self, face_img: np.ndarray) -> np.ndarray:
        if face_img.ndim == 3:
            gray_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
        elif face_img.ndim == 4:
            gray_img = cv2.cvtColor(face_img, cv2.COLOR_BGRA2GRAY)
        else:
            gray_img = face_img

        resized = cv2.resize(gray_img, (128, 128), interpolation=cv2.INTER_AREA)

        vec = self.hog.compute(resized).flatten().astype(np.float32)
        norm = np.linalg.norm(vec)

        return vec / max(norm, 1e-6)

    @staticmethod
    def crop_face(img: np.ndarray, x: int, y: int, w: int, h: int, margin: float = 0.15) -> np.ndarray:
        """Extract face from a photo by coordinates"""
        img_h, img_w = img.shape[:2]
        mx = int(w * margin)
        my = int(h * margin)
        x1 = max(0, x - mx)
        y1 = max(0, y - my)
        x2 = min(img_w, x + w + mx)
        y2 = min(img_h, y + h + my)

        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"Incorrect coordinates: x={x}, y={y}, w={w}, h={h}")

        return img[y1:y2, x1:x2]

    @staticmethod
    def _load_annotations(annotations_path: str) -> dict[tuple[str, str], tuple[int, int, int, int]]:
        """
        Parce file with face coordinates
        """
        ann_path = Path(annotations_path)
        if not ann_path.is_file():
            raise ValueError(f"File was not found: {annotations_path}")

        bboxes = {}
        with ann_path.open("r", encoding="utf-8") as f:
            reader = csv.reader(f, delimiter=';')
            for line_num, row in enumerate(reader, start=1):
                if not row or all(not cell.strip() for cell in row):
                    continue

                cleaned = [cell.strip().strip("()") for cell in row]
                if len(cleaned) < 7:
                    continue

                x, y, w, h = map(int, cleaned[1:5])
                person_id = cleaned[5]
                frame_num = cleaned[6]

                bboxes[(person_id, frame_num)] = (x, y, w, h)

        return bboxes

    def process_dir(self, input_dir: str, annotations_path: str,
                    output_dir: str = 'data/train_data/descriptors') -> None:
        """Process all the images in a directory
        Groups photos by person id, computes mean value of descriptors
        for each person and saves them in a txt file
        """
        dir_path = Path(input_dir)
        if not dir_path.exists() or not dir_path.is_dir():
            raise NotADirectoryError("Input directory does not exist")

        bboxes = self._load_annotations(annotations_path)
        valid_exts = ['.jpg', '.jpeg', '.png']
        grouped_descriptors = defaultdict(list)

        for file_path in dir_path.iterdir():
            if file_path.is_file() and file_path.suffix.lower() in valid_exts:
                person_id = file_path.name.split('.')[0]

                numbers = re.findall(r'\d+', file_path.stem.split('.', 1)[-1])
                frame_num = numbers[-1] if numbers else ""

                img = cv2.imread(str(file_path))
                if img is None:
                    continue

                if (person_id, frame_num) in bboxes:
                    x, y, w, h = bboxes[(person_id, frame_num)]
                    try:
                        img = self.crop_face(img, x, y, w, h)
                    except ValueError as e:
                        print(f"[Warning] {file_path.name}: {e}")
                        continue
                else:
                    print(
                        f"[Warning] coordinates not found {file_path.name} (id={person_id}, frame={frame_num})")
                    continue

                descriptor = self.extract(img)
                grouped_descriptors[person_id].append(descriptor)

        if not grouped_descriptors:
            raise RuntimeError('No descriptors found')

        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        for person_id, descriptors in grouped_descriptors.items():
            matrix = np.vstack(descriptors).astype(np.float32)
            np.savetxt(str(out_path / f"{person_id}_descriptors.txt"), matrix, fmt='%.6f')

    @staticmethod
    def save_descriptors(descriptors: np.ndarray, file_path: Path) -> None:
        """Save descriptors to a text file, as 1D vector"""
        np.savetxt(str(file_path), descriptors.reshape(1, -1), fmt='%.6f')
