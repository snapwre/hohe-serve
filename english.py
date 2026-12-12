"""English speech to text for the Hohe app interpreter: NVIDIA Parakeet TDT 0.6B v2 (CC-BY-4.0),
int8 ONNX through onnx-asr, on the CPU beside the Amharic model.

Chosen by measurement on 12 Dec 2026 (ml/tasks/asr/experiments/2026-12-12-app-english-eval):
best open model on Ethiopian speakers' English (WER 8.6% on the Speech Accent Archive set,
15.3% EdAcc African), 0.21 s for an 8 s turn on m8a.xlarge with 2 threads, about 1.5 GB RAM.
Two threads so an English turn leaves the other cores to Amharic (measured on the live box:
Amharic latency unchanged at idle, +35 to +67% only while English runs back to back).

Optional like translation: set ENGLISH_DIR to a folder with the onnx-asr Parakeet files
(encoder-model.int8.onnx, decoder_joint-model.int8.onnx, vocab.txt, config.json).
"""
from __future__ import annotations

import logging
import math
import os
import threading

import numpy as np

log = logging.getLogger("english")

ENGLISH_DIR = os.environ.get("ENGLISH_DIR", "").strip()
ENGLISH_THREADS = int(os.environ.get("ENGLISH_THREADS", "2"))
ENGLISH_MODEL_NAME = os.environ.get("ENGLISH_MODEL_NAME", "parakeet-tdt-0.6b-v2 int8")

_model = None
_lock = threading.Lock()


def ready() -> bool:
    return _model is not None


def load() -> bool:
    global _model
    if not ENGLISH_DIR:
        return False
    import onnx_asr
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = ENGLISH_THREADS
    so.inter_op_num_threads = 1
    m = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v2", ENGLISH_DIR, quantization="int8",
                            providers=["CPUExecutionProvider"], sess_options=so)
    _model = m.with_timestamps()
    _model.recognize(np.zeros(16000, dtype=np.float32), sample_rate=16000)  # warm up
    return True


def transcribe(samples: np.ndarray) -> dict:
    """16 kHz mono float32 -> {"text", "confidence"}; confidence is the mean token probability
    (English 0.9 and up; Amharic heard as English comes out much lower)."""
    if _model is None:
        raise RuntimeError("english not loaded")
    with _lock:  # one at a time: the session is set to 2 threads, the rest stay with Amharic
        r = _model.recognize(samples.astype(np.float32), sample_rate=16000)
    lp = [x for x in (getattr(r, "logprobs", None) or []) if x is not None]
    conf = float(np.mean([math.exp(x) for x in lp])) if lp else 0.0
    return {"text": (r.text or "").strip(), "confidence": round(conf, 3)}
