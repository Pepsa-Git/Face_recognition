import numpy as np

from pathlib import Path


class KNNFaceRecognizer:
    def __init__(
        self,
        descriptors: dict[str, np.ndarray],
        threshold: float = 1.25,
        ratio_threshold: float = 0.92,
    ) -> None:
        self.names: list[str] = []
        raw_vectors: list[np.ndarray] = []
        self.threshold = threshold
        self.ratio_threshold = ratio_threshold

        for name, mat in descriptors.items():
            arr = np.atleast_2d(np.asarray(mat, dtype=np.float32))
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
            for row in arr:
                if np.all(row == 0):
                    continue
                self.names.append(name)
                raw_vectors.append(row)

        if not raw_vectors:
            raise ValueError("No valid descriptors")

        raw_matrix = np.vstack(raw_vectors)

        self.mean_vec = raw_matrix.mean(axis=0, keepdims=True)
        centered = raw_matrix - self.mean_vec
        norms = np.linalg.norm(centered, axis=1, keepdims=True)
        centered = centered / np.maximum(norms, 1e-6)

        self.vectors = centered

    @classmethod
    def from_directory(
        cls,
        descriptors_dir: str | Path,
        threshold: float = 1.25,
        ratio_threshold: float = 0.92,
    ) -> "KNNFaceRecognizer":
        dir_path = Path(descriptors_dir)
        if not dir_path.exists():
            raise FileNotFoundError(f"{descriptors_dir} is not a valid directory")

        descriptors: dict[str, np.ndarray] = {}
        for file_path in sorted(dir_path.glob("*_descriptors.txt")):
            person_id = file_path.stem.split("_")[0]
            arr = np.atleast_2d(np.loadtxt(file_path, dtype=np.float32))
            if person_id in descriptors:
                descriptors[person_id] = np.vstack([descriptors[person_id], arr])
            else:
                descriptors[person_id] = arr

        if not descriptors:
            raise FileNotFoundError(f"No descriptors in directory: {descriptors_dir}")

        return cls(descriptors=descriptors, threshold=threshold, ratio_threshold=ratio_threshold)

    def predict(self, query_vec: np.ndarray, debug: bool = False) -> str:
        q = np.asarray(query_vec, dtype=np.float32).flatten()
        q = np.nan_to_num(q, nan=0.0, posinf=0.0, neginf=0.0)

        q_centered = q - self.mean_vec.flatten()
        q_norm = np.linalg.norm(q_centered)
        if q_norm < 1e-6:
            return "unknown"
        q_centered = q_centered / q_norm

        distances = np.linalg.norm(self.vectors - q_centered, axis=1)
        order = np.argsort(distances)
        best_idx = int(order[0])
        best_dist = float(distances[best_idx])
        best_name = self.names[best_idx]

        second_dist = best_dist
        for idx in order[1:]:
            if self.names[int(idx)] != best_name:
                second_dist = float(distances[int(idx)])
                break

        if debug:
            top5 = [(self.names[int(i)], round(float(distances[int(i)]), 4)) for i in order[:5]]
            print(f"[KNN] top5={top5}, ratio={best_dist / max(second_dist, 1e-6):.3f}")

        ratio = best_dist / max(second_dist, 1e-6)
        if best_dist > self.threshold or ratio > self.ratio_threshold:
            return "unknown"
        return best_name