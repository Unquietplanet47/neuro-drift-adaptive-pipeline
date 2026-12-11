"""Reproducible benchmark comparing Static vs. Adaptive Sensing + EWC Continual Learning."""

import numpy as np
from src.data.stream_simulator import DriftConfig, NeuralStreamSimulator
from src.info_theory.stability import StabilityTracker
from src.models.continual_decoder import ContinualNeuralDecoder, DecoderConfig
from src.sensing.adaptive_sensor import AdaptiveSensorPolicy, SensingBudgetConfig


def generate_synthetic_emg(
    n_channels: int = 16,
    n_samples: int = 24000,
    n_classes: int = 4,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generates multi-channel rhythmic sEMG-like bursts with informative & noisy channels."""
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(n_classes), n_samples // n_classes)
    signals = rng.normal(0.0, 0.25, size=(n_channels, n_samples)).astype(np.float32)

    # Embed task-relevant bursts in channels 0..5
    t = np.linspace(0, 60 * np.pi, n_samples, dtype=np.float32)
    for cls in range(n_classes):
        idx = labels == cls
        ch_primary = cls % 6
        ch_secondary = (cls + 2) % 6
        signals[ch_primary, idx] += 1.8 * np.sin(t[idx] * (cls + 1))
        signals[ch_secondary, idx] += 1.4 * np.cos(t[idx] * (cls + 1))

    return signals, labels


def run_experiment() -> None:
    n_channels, n_classes = 16, 4
    signals, labels = generate_synthetic_emg(n_channels=n_channels, n_classes=n_classes)

    drift_cfg = DriftConfig(
        gain_drift_rate=0.004,
        baseline_wander_std=0.03,
        dropout_prob_per_step=0.002,
        noise_floor_growth=0.0004,
        seed=42,
    )

    # Stream 1: Baseline Static Decoder (all 16 channels, no continual adaptation)
    sim_static = NeuralStreamSimulator(signals, labels, drift_config=drift_cfg)
    packets_static = list(sim_static.stream())

    static_decoder = ContinualNeuralDecoder(
        config=DecoderConfig(n_channels=n_channels, n_classes=n_classes, adapt_steps=40, lr=5e-3),
        seed=42,
    )
    # Train on initial 40 calibration packets, then freeze
    static_decoder.adapt(packets_static[:40])

    static_correct = sum(
        int(static_decoder.predict(pkt)[0] == pkt.label)
        for pkt in packets_static[40:]
    )
    static_acc = static_correct / len(packets_static[40:])

    # Stream 2: Adaptive Top-6 Channel Gating + CKA-Triggered EWC Continual Learning
    sim_adaptive = NeuralStreamSimulator(signals, labels, drift_config=drift_cfg)
    packets_adaptive = list(sim_adaptive.stream())

    policy = AdaptiveSensorPolicy(
        n_channels=n_channels,
        config=SensingBudgetConfig(max_active_channels=6, exploration_rate=0.05, seed=42),
    )
    tracker = StabilityTracker(window_size=25, cka_threshold=0.82)
    adaptive_decoder = ContinualNeuralDecoder(
        config=DecoderConfig(
            n_channels=n_channels,
            n_classes=n_classes,
            adapt_steps=40,
            lr=5e-3,
            ewc_lambda=25.0,
        ),
        seed=42,
    )

    # Initial calibration on first 40 packets
    calib_packets = packets_adaptive[:40]
    calib_feats = np.vstack([tracker.extract_channel_features(p) for p in calib_packets])
    calib_labels = np.array([int(p.label) for p in calib_packets])
    policy.update_utility(calib_feats, calib_labels, np.ones(n_channels, dtype=bool))

    gated_calib = [policy.gate_packet(p) for p in calib_packets]
    adaptive_decoder.adapt(gated_calib)
    adaptive_decoder.consolidate_weights(gated_calib)

    # Switch to fast online adaptation steps
    adaptive_decoder.config.adapt_steps = 8

    adaptive_correct = 0
    recent_buffer = list(gated_calib[-16:])
    for pkt in packets_adaptive[40:]:
        metrics = tracker.update(pkt)
        gated = policy.gate_packet(pkt)
        recent_buffer.append(gated)
        if len(recent_buffer) > 16:
            recent_buffer.pop(0)

        if metrics and metrics.drift_detected:
            adaptive_decoder.adapt(recent_buffer)
            tracker.reset_reference()

        pred, _ = adaptive_decoder.predict(gated)
        adaptive_correct += int(pred == pkt.label)

    adaptive_acc = adaptive_correct / len(packets_adaptive[40:])
    bandwidth_savings = (1.0 - (6 / n_channels)) * 100.0

    print("\n=== Longitudinal Drift Benchmark Results ===")
    print(f"Static Decoder (16/16 ch, no adaptation):      {static_acc:.1%} accuracy")
    print(f"Adaptive + EWC (6/16 ch, drift-triggered):    {adaptive_acc:.1%} accuracy")
    print(f"Sensor Bandwidth / Active Channel Reduction:  {bandwidth_savings:.1f}%")
    print(f"Drift-Triggered Adaptation Cycles:            {adaptive_decoder.adaptation_count}")


if __name__ == "__main__":
    run_experiment()