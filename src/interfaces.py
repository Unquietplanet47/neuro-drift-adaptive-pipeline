from dataclasses import dataclass
import numpy as np


@dataclass
class NeuralPacket:
    """Single time-windowed packet from a multi-channel neuroelectronic sensor."""
    session_id: str
    timestamp_ms: float
    signals: np.ndarray          # Shape: (channels, window_samples)
    active_mask: np.ndarray      # Shape: (channels,), bool mask of active sensors
    label: int | None = None     # Optional behavioral ground truth for adaptation


@dataclass
class StabilityMetrics:
    """Information-theoretic and representational stability telemetry."""
    cka_similarity: float        # Centered Kernel Alignment vs. reference session
    mean_mutual_info: float      # Mean channel-to-task mutual information
    redundancy_index: float      # Population coupling / redundant information score
    drift_detected: bool         # True if stability crosses adaptation threshold
