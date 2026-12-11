import numpy as np
from fastapi.testclient import TestClient
from src.interfaces import NeuralPacket
from src.models.continual_decoder import ContinualNeuralDecoder, DecoderConfig
from src.serving.app import app


def test_continual_decoder_ewc_adaptation():
    rng = np.random.default_rng(7)
    cfg = DecoderConfig(n_channels=8, n_classes=2, adapt_steps=10, lr=1e-2)
    decoder = ContinualNeuralDecoder(config=cfg)

    packets = [
        NeuralPacket(
            session_id="s1",
            timestamp_ms=float(i * 50),
            signals=(rng.normal(0, 0.5, size=(8, 30)) + (i % 2) * 2.0).astype(np.float32),
            active_mask=np.ones(8, dtype=bool),
            label=i % 2,
        )
        for i in range(16)
    ]

    loss_before = decoder.adapt(packets)
    decoder.consolidate_weights(packets)
    loss_after = decoder.adapt(packets)

    assert loss_after <= loss_before
    pred, probs = decoder.predict(packets[0])
    assert pred in (0, 1)
    assert np.isclose(sum(probs), 1.0, atol=1e-4)


def test_fastapi_infer_endpoint():
    client = TestClient(app)
    assert client.get("/health").status_code == 200

    payload = {
        "session_id": "test_session",
        "timestamp_ms": 100.0,
        "signals": np.ones((16, 40), dtype=float).tolist(),
        "active_mask": [True] * 16,
        "label": 1,
    }
    resp = client.post("/infer", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["selected_channels"]) == 6
    assert body["predicted_class"] in (0, 1, 2, 3)