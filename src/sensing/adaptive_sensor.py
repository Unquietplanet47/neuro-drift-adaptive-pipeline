from dataclasses import dataclass
import numpy as np
from sklearn.feature_selection import mutual_info_classif
from src.interfaces import NeuralPacket


@dataclass
class SensingBudgetConfig:
    """Hardware and bandwidth constraints for adaptive neural sensing."""
    max_active_channels: int = 6         # Power/bandwidth budget (top-k channels)
    exploration_rate: float = 0.1        # Epsilon-greedy probing of dormant channels
    ema_decay: float = 0.85              # Smoothing factor for channel utility scores
    seed: int = 42


class AdaptiveSensorPolicy:
    """Information-preserving channel selection policy under resource constraints."""

    def __init__(self, n_channels: int, config: SensingBudgetConfig | None = None) -> None:
        if n_channels < 1:
            raise ValueError("n_channels must be >= 1")
        self.n_channels = n_channels
        self.config = config or SensingBudgetConfig()
        if self.config.max_active_channels > n_channels:
            raise ValueError("max_active_channels cannot exceed n_channels")

        self.rng = np.random.default_rng(self.config.seed)
        self.channel_scores = np.ones(n_channels, dtype=np.float32) / n_channels

    def update_utility(self, features: np.ndarray, labels: np.ndarray, active_mask: np.ndarray) -> None:
        """Updates per-channel information utility scores using labeled calibration windows."""
        if features.shape[0] < 5 or len(np.unique(labels)) < 2:
            return

        mi = mutual_info_classif(features, labels, random_state=self.config.seed).astype(np.float32)
        mi = mi * active_mask.astype(np.float32)

        total = float(mi.sum())
        if total > 1e-8:
            normalized_mi = mi / total
            decay = self.config.ema_decay
            self.channel_scores = (decay * self.channel_scores) + ((1.0 - decay) * normalized_mi)

    def select_channels(self, hardware_mask: np.ndarray) -> np.ndarray:
        """Selects up to max_active_channels from currently healthy hardware channels."""
        healthy_indices = np.where(hardware_mask)[0]
        selected_mask = np.zeros(self.n_channels, dtype=bool)

        if len(healthy_indices) == 0:
            return selected_mask

        budget = min(self.config.max_active_channels, len(healthy_indices))

        # Epsilon-greedy exploration to detect if previously uninformative channels gained signal
        if self.rng.random() < self.config.exploration_rate:
            chosen = self.rng.choice(healthy_indices, size=budget, replace=False)
        else:
            healthy_scores = self.channel_scores[healthy_indices]
            top_local = np.argsort(healthy_scores)[::-1][:budget]
            chosen = healthy_indices[top_local]

        selected_mask[chosen] = True
        return selected_mask

    def gate_packet(self, packet: NeuralPacket) -> NeuralPacket:
        """Applies adaptive sensing policy to zero out un-sampled channels."""
        policy_mask = self.select_channels(packet.active_mask)
        gated_signals = packet.signals.copy()
        gated_signals[~policy_mask] = 0.0

        return NeuralPacket(
            session_id=packet.session_id,
            timestamp_ms=packet.timestamp_ms,
            signals=gated_signals,
            active_mask=policy_mask,
            label=packet.label,
        )