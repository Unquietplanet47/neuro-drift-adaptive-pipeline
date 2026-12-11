import numpy as np
from src.interfaces import NeuralPacket
from src.sensing.adaptive_sensor import AdaptiveSensorPolicy, SensingBudgetConfig


def test_adaptive_sensor_enforces_bandwidth_budget():
    policy = AdaptiveSensorPolicy(
        n_channels=16,
        config=SensingBudgetConfig(max_active_channels=4, exploration_rate=0.0),
    )
    pkt = NeuralPacket(
        session_id="s1",
        timestamp_ms=0.0,
        signals=np.ones((16, 40), dtype=np.float32),
        active_mask=np.ones(16, dtype=bool),
    )
    gated = policy.gate_packet(pkt)
    assert gated.active_mask.sum() == 4
    assert np.count_nonzero(gated.signals.sum(axis=1)) == 4


def test_adaptive_sensor_prioritizes_informative_channels():
    rng = np.random.default_rng(10)
    n_samples, n_channels = 80, 8
    labels = np.array([0, 1] * 40)

    # Channels 2 and 5 carry strong task signal; others are pure noise
    features = rng.normal(0, 0.2, size=(n_samples, n_channels)).astype(np.float32)
    features[:, 2] += labels * 3.0
    features[:, 5] -= labels * 3.0

    policy = AdaptiveSensorPolicy(
        n_channels=n_channels,
        config=SensingBudgetConfig(max_active_channels=2, exploration_rate=0.0, ema_decay=0.1),
    )
    policy.update_utility(features, labels, np.ones(n_channels, dtype=bool))

    selected = policy.select_channels(np.ones(n_channels, dtype=bool))
    assert selected[2] and selected[5]
    assert selected.sum() == 2