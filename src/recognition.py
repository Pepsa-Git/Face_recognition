import numpy as np

from pathlib import Path


class KNNFaceRecognizer:
    def __init__(self, descriptors: dict[str, np.ndarray], threshold: float = 0.65) -> None:
        """Recognize faces in an image
        threshold: max Euclidean distance to nearest neighbor in L2-normalized HOG space.
        For normalized vectors distance in [0, 2].
        """
        self.names: list[str] = []
        self.vectors: list[np.ndarray] = []
        self.threshold = threshold

        for name, mat in descriptors.items():
            arr = np.atleast_2d(np.asarray(mat, dtype=np.float32))
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            arr = arr / np.maximum(norms, 1e-6)
            for row in arr:
                self.names.append(name)
                self.vectors.append(row)

        if not self.vectors:
            raise ValueError("No descriptors provided")

        self.vectors = np.vstack(self.vectors)

    @classmethod
    def from_directory(cls, descriptors_dir: str | Path, threshold: float = 0.65) -> "KNNFaceRecognizer":
        dir_path = Path(descriptors_dir)
        if not dir_path.exists():
            raise FileNotFoundError(f"{descriptors_dir} is not a valid directory")

        descriptors: dict[str, np.ndarray] = {}
        for file_path in dir_path.glob("*_descriptors.txt"):
            person_id = file_path.stem.split("_")[0]
            arr = np.loadtxt(file_path, dtype=np.float32)
            arr = np.atleast_2d(arr)
            if person_id in descriptors:
                descriptors[person_id] = np.vstack([descriptors[person_id], arr])
            else:
                descriptors[person_id] = arr

        if not descriptors:
            raise FileNotFoundError(f"No descriptors in directory: {descriptors_dir}")

        return cls(descriptors=descriptors, threshold=threshold)

    def predict(self, query_vec: np.ndarray) -> str:
        q = np.asarray(query_vec, dtype=np.float32).flatten()
        q = q / max(np.linalg.norm(q), 1e-6)

        distances = np.linalg.norm(self.vectors - q, axis=1)
        min_idx = int(np.argmin(distances))
        if distances[min_idx] > self.threshold:
            return "unknown"
        return self.names[min_idx]