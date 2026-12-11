from collections import deque
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from src.info_theory.stability import StabilityTracker
from src.interfaces import NeuralPacket
from src.models.continual_decoder import ContinualNeuralDecoder, DecoderConfig
from src.sensing.adaptive_sensor import AdaptiveSensorPolicy, SensingBudgetConfig

app = FastAPI(
    title="NeuroDrift Adaptive Neuroelectronic Engine",
    version="0.1.0",
    description="Closed-loop adaptive sensing, drift telemetry, and continual neural decoding.",
)

N_CHANNELS = 16
tracker = StabilityTracker(window_size=10, cka_threshold=0.75)
sensor_policy = AdaptiveSensorPolicy(
    n_channels=N_CHANNELS,
    config=SensingBudgetConfig(max_active_channels=6, exploration_rate=0.05),
)
decoder = ContinualNeuralDecoder(config=DecoderConfig(n_channels=N_CHANNELS, n_classes=4))
calibration_buffer: deque[NeuralPacket] = deque(maxlen=16)


class PacketRequest(BaseModel):
    session_id: str = "session_01"
    timestamp_ms: float
    signals: list[list[float]] = Field(..., description="Shape: (n_channels, window_samples)")
    active_mask: list[bool]
    label: int | None = None


class PacketResponse(BaseModel):
    predicted_class: int
    probabilities: list[float]
    selected_channels: list[int]
    drift_detected: bool
    cka_similarity: float | None
    adaptation_count: int


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/infer", response_model=PacketResponse)
def infer_and_adapt(req: PacketRequest) -> PacketResponse:
    signals_np = np.array(req.signals, dtype=np.float32)
    mask_np = np.array(req.active_mask, dtype=bool)

    if signals_np.ndim != 2 or signals_np.shape[0] != N_CHANNELS:
        raise HTTPException(status_code=422, detail=f"Expected {N_CHANNELS} channels")

    raw_packet = NeuralPacket(
        session_id=req.session_id,
        timestamp_ms=req.timestamp_ms,
        signals=signals_np,
        active_mask=mask_np,
        label=req.label,
    )

    # 1. Track representational stability on incoming neural stream
    metrics = tracker.update(raw_packet)

    # 2. Gate channels under power/bandwidth budget
    gated_packet = sensor_policy.gate_packet(raw_packet)
    if gated_packet.label is not None:
        calibration_buffer.append(gated_packet)

    # 3. Trigger continual adaptation when representational drift breaches threshold
    drift_flag = bool(metrics and metrics.drift_detected)
    if drift_flag and len(calibration_buffer) >= 8:
        decoder.adapt(list(calibration_buffer))

    # 4. Predict behavioral class
    pred_class, probs = decoder.predict(gated_packet)
    selected = [int(i) for i in np.where(gated_packet.active_mask)[0]]

    return PacketResponse(
        predicted_class=pred_class,
        probabilities=probs,
        selected_channels=selected,
        drift_detected=drift_flag,
        cka_similarity=metrics.cka_similarity if metrics else None,
        adaptation_count=decoder.adaptation_count,
    )