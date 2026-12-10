import numpy as np
from src.data.stream_simulator import DriftConfig, NeuralStreamSimulator


def test_stream_packet_shapes_and_timestamps():
    n_channels, total_samples = 16, 1000
    signals = np.ones((n_channels, total_samples), dtype=np.float32)
    labels = np.zeros(total_samples, dtype=int)
    labels[500:] = 1

    sim = NeuralStreamSimulator(
        signals=signals,
        labels=labels,
        sample_rate_hz=200.0,
        window_ms=200.0,  # 40 samples
        step_ms=50.0,     # 10 samples
        drift_config=DriftConfig(gain_drift_rate=0.0, baseline_wander_std=0.0, dropout_prob_per_step=0.0, noise_floor_growth=0.0),
    )

    packets = list(sim.stream())
    assert len(packets) == 97
    assert packets[0].signals.shape == (16, 40)
    assert packets[0].timestamp_ms == 0.0
    assert packets[1].timestamp_ms == 50.0
    assert packets[0].label == 0
    assert packets[-1].label == 1


def test_progressive_channel_dropout_preserves_minimum_channel():
    signals = np.ones((8, 2000), dtype=np.float32)
    labels = np.ones(2000, dtype=int)

    sim = NeuralStreamSimulator(
        signals=signals,
        labels=labels,
        drift_config=DriftConfig(dropout_prob_per_step=0.25, seed=7),
    )

    packets = list(sim.stream())
    assert packets[-1].active_mask.sum() >= 1
    dropped = ~packets[-1].active_mask
    if dropped.any():
        assert np.all(packets[-1].signals[dropped] == 0.0)
