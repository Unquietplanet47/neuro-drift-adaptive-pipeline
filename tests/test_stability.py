import numpy as np
from src.interfaces import NeuralPacket
from src.info_theory.stability import StabilityTracker, linear_cka, population_redundancy_index


def test_linear_cka_invariance_and_drift():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(40, 8))
    # Isotropic scaling preserves CKA = 1.0
    assert np.isclose(linear_cka(x, x * 3.5), 1.0, atol=1e-5)

    # Uncorrelated noise drops CKA near 0
    z = rng.normal(size=(40, 8))
    assert linear_cka(x, z) < 0.35


def test_population_redundancy_index():
    rng = np.random.default_rng(1)
    base = rng.normal(size=(100, 1))
    redundant = np.hstack([base + 0.05 * rng.normal(size=(100, 1)) for _ in range(4)])
    independent = rng.normal(size=(100, 4))

    assert population_redundancy_index(redundant) > 0.95
    assert population_redundancy_index(independent) < 0.25


def test_stability_tracker_detects_drift():
    rng = np.random.default_rng(2)
    tracker = StabilityTracker(window_size=10, cka_threshold=0.75)

    # First 10 packets establish reference distribution
    metrics = None
    for i in range(10):
        pkt = NeuralPacket(
            session_id="s1",
            timestamp_ms=float(i * 50),
            signals=rng.normal(loc=1.0, scale=0.1, size=(4, 20)).astype(np.float32),
            active_mask=np.ones(4, dtype=bool),
            label=i % 2,
        )
        metrics = tracker.update(pkt)

    assert metrics is not None
    assert not metrics.drift_detected
    assert np.isclose(metrics.cka_similarity, 1.0)

    # Next 10 packets introduce severe channel permutation/drift
    for i in range(10, 20):
        shifted = rng.normal(loc=5.0, scale=2.0, size=(4, 20)).astype(np.float32)
        shifted[0] *= 10.0
        pkt = NeuralPacket(
            session_id="s1",
            timestamp_ms=float(i * 50),
            signals=shifted,
            active_mask=np.array([True, False, False, True]),
            label=i % 2,
        )
        metrics = tracker.update(pkt)

    assert metrics is not None
    assert metrics.drift_detected
    assert metrics.cka_similarity < 0.75