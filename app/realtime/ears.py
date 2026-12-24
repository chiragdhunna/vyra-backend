"""A neural voice detector: is this a person talking, however quietly?

Loudness alone misses soft speech and trips over fans. This is Silero's tiny
model, which ships inside faster-whisper, run directly so it can follow a live
stream. It costs about 0.2 ms of CPU for every 32 ms of sound.
"""

import logging
import os
from typing import Optional

logger = logging.getLogger("vyra.ears")

FRAME_MS = 32  # the model only accepts 512 samples at 16 kHz
RATE = 16000
_CONTEXT = 64

_model = None
_unavailable = False


def _load():
    global _model, _unavailable
    if _model is None and not _unavailable:
        try:
            import faster_whisper
            import onnxruntime

            options = onnxruntime.SessionOptions()
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            options.log_severity_level = 3
            folder = os.path.join(os.path.dirname(faster_whisper.__file__), "assets")
            name = next(f for f in sorted(os.listdir(folder)) if f.startswith("silero_vad") and f.endswith(".onnx"))
            _model = onnxruntime.InferenceSession(
                os.path.join(folder, name), options, providers=["CPUExecutionProvider"]
            )
            if [i.name for i in _model.get_inputs()] != ["input", "h", "c"]:
                raise RuntimeError("unfamiliar model layout")
        except Exception as exc:  # noqa: BLE001 - loudness still works
            logger.warning("neural voice detector unavailable (%s); using loudness", exc)
            _model, _unavailable = None, True
    return _model


class VoiceDetector:
    """How likely each 32 ms frame is to be speech. One per call: it remembers."""

    def __init__(self, model) -> None:
        import numpy

        self._np = numpy
        self._model = model
        self.reset()

    def reset(self) -> None:
        np = self._np
        self._h = np.zeros((1, 1, 128), np.float32)
        self._c = np.zeros((1, 1, 128), np.float32)
        self._context = np.zeros(_CONTEXT, np.float32)

    def __call__(self, frame: bytes) -> float:
        np = self._np
        samples = np.frombuffer(frame, "<i2").astype(np.float32) / 32768.0
        window = np.concatenate([self._context, samples])[None]
        prob, self._h, self._c = self._model.run(
            None, {"input": window, "h": self._h, "c": self._c}
        )
        self._context = samples[-_CONTEXT:]
        return float(prob.ravel()[0])


def build_detector(kind: str, sample_rate: int) -> Optional[VoiceDetector]:
    if kind.strip().lower() != "neural" or sample_rate != RATE:
        return None
    model = _load()
    return VoiceDetector(model) if model is not None else None
