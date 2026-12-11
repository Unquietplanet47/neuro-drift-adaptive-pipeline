from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.interfaces import NeuralPacket


@dataclass
class DecoderConfig:
    """Configuration for the 1D-CNN decoder and EWC continual adaptation."""
    n_channels: int = 16
    n_classes: int = 4
    hidden_dim: int = 32
    lr: float = 1e-3
    ewc_lambda: float = 50.0     # Regularization strength against catastrophic forgetting
    adapt_steps: int = 5         # Gradient steps per drift-triggered adaptation cycle


class _TemporalCNN(nn.Module):
    """Lightweight 1D convolutional decoder for multi-channel time-series windows."""

    def __init__(self, n_channels: int, hidden_dim: int, n_classes: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(n_channels, hidden_dim, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.head = nn.Linear(hidden_dim, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch, channels, window_samples)
        h = F.relu(self.conv1(x))
        h = F.relu(self.conv2(h))
        pooled = h.mean(dim=-1)
        return self.head(pooled)


class ContinualNeuralDecoder:
    """Neural decoder with Elastic Weight Consolidation (EWC) for drift adaptation."""

    def __init__(self, config: DecoderConfig | None = None, seed: int = 42) -> None:
        torch.manual_seed(seed)
        self.config = config or DecoderConfig()
        self.model = _TemporalCNN(
            n_channels=self.config.n_channels,
            hidden_dim=self.config.hidden_dim,
            n_classes=self.config.n_classes,
        )
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.config.lr)
        self._anchor_params: dict[str, torch.Tensor] = {}
        self._fisher_diag: dict[str, torch.Tensor] = {}
        self.adaptation_count: int = 0

    def _to_tensor(self, packets: list[NeuralPacket]) -> tuple[torch.Tensor, torch.Tensor | None]:
        x_np = np.stack([p.signals for p in packets], axis=0)
        x = torch.from_numpy(x_np).float()
        if all(p.label is not None for p in packets):
            y = torch.tensor([int(p.label) for p in packets], dtype=torch.long)
            return x, y
        return x, None

    def consolidate_weights(self, reference_packets: list[NeuralPacket]) -> None:
        """Computes diagonal Fisher Information Matrix to protect critical weights."""
        x, y = self._to_tensor(reference_packets)
        if y is None:
            raise ValueError("Reference packets must include labels for Fisher estimation")

        self.model.eval()
        self.optimizer.zero_grad()
        logits = self.model(x)
        loss = F.cross_entropy(logits, y)
        loss.backward()

        self._anchor_params = {
            name: param.detach().clone()
            for name, param in self.model.named_parameters()
        }
        self._fisher_diag = {
            name: (param.grad.detach() ** 2).clone()
            for name, param in self.model.named_parameters()
            if param.grad is not None
        }

    def _ewc_penalty(self) -> torch.Tensor:
        if not self._anchor_params:
            return torch.tensor(0.0)
        penalty = torch.tensor(0.0)
        for name, param in self.model.named_parameters():
            if name in self._fisher_diag:
                diff = param - self._anchor_params[name]
                penalty = penalty + torch.sum(self._fisher_diag[name] * (diff ** 2))
        return 0.5 * self.config.ewc_lambda * penalty

    def adapt(self, packets: list[NeuralPacket]) -> float:
        """Updates decoder weights on drifted packets while penalizing weight drift."""
        x, y = self._to_tensor(packets)
        if y is None:
            raise ValueError("Labeled packets are required for supervised adaptation")

        self.model.train()
        final_loss = 0.0
        for _ in range(self.config.adapt_steps):
            self.optimizer.zero_grad()
            logits = self.model(x)
            loss = F.cross_entropy(logits, y) + self._ewc_penalty()
            loss.backward()
            self.optimizer.step()
            final_loss = float(loss.item())

        self.adaptation_count += 1
        return final_loss

    @torch.no_grad()
    def predict(self, packet: NeuralPacket) -> tuple[int, list[float]]:
        """Runs real-time inference on a single NeuralPacket."""
        self.model.eval()
        x = torch.from_numpy(packet.signals[None, ...]).float()
        logits = self.model(x)
        probs = torch.softmax(logits, dim=-1).squeeze(0).tolist()
        pred_class = int(np.argmax(probs))
        return pred_class, probs