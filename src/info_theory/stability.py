from collections import deque
import numpy as np
from sklearn.feature_selection import mutual_info_classif
from src.interfaces import NeuralPacket, StabilityMetrics


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Computes Linear Centered Kernel Alignment (CKA) between two representation matrices.

    Args:
        x: Reference representations of shape (n_samples, n_features_x).
        y: Current representations of shape (n_samples, n_features_y).

    Returns:
        Scalar similarity in [0.0, 1.0].
    """
    if x.shape[0] != y.shape[0] or x.shape[0] < 2:
        raise ValueError("CKA requires matching sample counts >= 2")

    x_centered = x - x.mean(axis=0, keepdims=True)
    y_centered = y - y.mean(axis=0, keepdims=True)

    cross_cov = x_centered.T @ y_centered
    hsic_xy = np.sum(cross_cov ** 2)
    hsic_xx = np.sum((x_centered.T @ x_centered) ** 2)
    hsic_yy = np.sum((y_centered.T @ y_centered) ** 2)

    denom = np.sqrt(hsic_xx * hsic_yy)
    if denom < 1e-12:
        return 0.0
    return float(np.clip(hsic_xy / denom, 0.0, 1.0))


def population_redundancy_index(features: np.ndarray) -> float:
    """Estimates redundant population coupling across channels (mean off-diagonal |r|)."""
    if features.shape[1] < 2:
        return 0.0
    stds = features.std(axis=0)
    valid = stds > 1e-8
    if valid.sum() < 2:
        return 0.0

    corr = np.corrcoef(features[:, valid], rowvar=False)
    n = corr.shape[0]
    off_diag = corr[~np.eye(n, dtype=bool)]
    return float(np.mean(np.abs(off_diag)))


class StabilityTracker:
    """Sliding-window tracker for representational drift and information preservation."""

    def __init__(
        self,
        window_size: int = 50,
        cka_threshold: float = 0.75,
        seed: int = 42,
    ) -> None:
        self.window_size = window_size
        self.cka_threshold = cka_threshold
        self.seed = seed
        self._reference_features: np.ndarray | None = None
        self._buffer_features: deque[np.ndarray] = deque(maxlen=window_size)
        self._buffer_labels: deque[int] = deque(maxlen=window_size)

    @staticmethod
    def extract_channel_features(packet: NeuralPacket) -> np.ndarray:
        """Extracts RMS envelope per channel as a fast baseline neural representation."""
        rms = np.sqrt(np.mean(packet.signals ** 2, axis=1))
        return rms * packet.active_mask.astype(np.float32)

    def update(self, packet: NeuralPacket) -> StabilityMetrics | None:
        """Ingests a NeuralPacket and returns StabilityMetrics once buffer is full."""
        feat = self.extract_channel_features(packet)
        self._buffer_features.append(feat)
        if packet.label is not None:
            self._buffer_labels.append(packet.label)

        if len(self._buffer_features) < self.window_size:
            return None

        current_matrix = np.vstack(self._buffer_features)
        if self._reference_features is None:
            self._reference_features = current_matrix.copy()

        cka = linear_cka(self._reference_features, current_matrix)
        redundancy = population_redundancy_index(current_matrix)

        mean_mi = 0.0
        if len(self._buffer_labels) == self.window_size:
            labels_arr = np.array(self._buffer_labels)
            if len(np.unique(labels_arr)) > 1:
                mi_scores = mutual_info_classif(
                    current_matrix, labels_arr, random_state=self.seed
                )
                mean_mi = float(np.mean(mi_scores))

        return StabilityMetrics(
            cka_similarity=cka,
            mean_mutual_info=mean_mi,
            redundancy_index=redundancy,
            drift_detected=(cka < self.cka_threshold),
        )
        
        #--------------------------------------
def reset_reference(self) -> None:
        """Updates the baseline reference representation after successful adaptation."""
        if len(self._buffer_features) == self.window_size:
            self._reference_features = np.vstack(self._buffer_features).copy()