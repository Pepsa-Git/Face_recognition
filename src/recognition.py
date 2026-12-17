import numpy as np

from pathlib import Path


class KNNFaceRecognizer:
    def __init__(self, descriptors: dict, threshold: float = 0.6) -> None:
        self.names = list(descriptors.keys())
        self.vectors = np.array([descriptors[n] for n in self.names])
        self.threshold = threshold

    @classmethod
    def from_directory(
            cls,
            descriptors_dir: str | Path,
            threshold: float = 0.6
    ) -> "KNNFaceRecognizer":
        dir_path = Path(descriptors_dir)
        if not dir_path.exists():
            raise FileNotFoundError(f"{descriptors_dir} is not a valid directory")

        descriptors = {}
        for file_path in dir_path.glob("*_descriptors.txt"):
            person_id = file_path.stem.split("_")[0]

            vector = np.loadtxt(file_path, dtype=np.float32).flatten()
            descriptors[person_id] = vector

        if not descriptors:
            raise FileNotFoundError(f"No descriptors in directory: {descriptors_dir}")

        return cls(descriptors=descriptors, threshold=threshold)

    def predict(self, query_vec: np.ndarray) -> str:
        distances = np.linalg.norm(self.vectors - query_vec, axis=1)
        min_idx = np.argmin(distances)
        if distances[min_idx] > self.threshold:
            return "unknown"
        return self.names[min_idx]