"""Languages beside Amharic: one CTC model per language, each decoded its own way.

Amharic stays where it always was (serve.py, greedy, MODEL_DIR). Every other
language is configuration, not code:

    LANG_MODELS="orm=/model-orm|hohe-asr-oromo v0.3"

that is, `code=folder|display name`, several separated by `;`. The folder is a
release folder as it sits in the bucket: the Hugging Face files, plus an
optional `decoder.json` that says how to turn the model's output into words.
Today that is pyctcdecode with a KenLM n-gram and its unigram list:

    {"decoder": "pyctcdecode", "lm": "lm/lm-5gram.bin", "unigrams": "lm/unigrams.txt",
     "alpha": 0.4, "beta": 0.0, "beam_width": 64}

Without a decoder.json the model is decoded greedily, like Amharic.

Two details matter for the language model and both come from the Oromo runs
(ml/tasks/asr/experiments/2026-11-28-orm-v01/box/lm.py, the code that scored the
published numbers; this repeats it rather than approximating it):

* Punctuation (except the apostrophe, a letter in Afaan Oromoo) and the
  language tags are columns the LM text never contains. Their probability is
  moved into the blank before the beam search, so the beam only builds words
  the LM can spell.
* The unigram list is passed. For Oromo the beam without it is worse than
  greedy; the Amharic finding (the list hurts) did not carry over. Measure per
  language and say so in decoder.json.

A language that fails to load is logged and left out. Amharic must never stop
answering because an extra language could not start.
"""
from __future__ import annotations

import ctypes
import json
import logging
import os
import re
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

log = logging.getLogger("langs")

SR = 16000
#: What a caller may write for a language, mapped to ISO 639-3. OpenAI clients
#: send ISO 639-1 (`am`, `om`); our own code uses 639-3; people type names.
ALIASES = {
    "am": "amh", "amh": "amh", "amharic": "amh", "amarigna": "amh", "amaariffaa": "amh",
    "om": "orm", "orm": "orm", "gaz": "orm", "oromo": "orm", "afaan oromoo": "orm",
    "afan oromo": "orm", "oromiffa": "orm", "oromifa": "orm", "afaan-oromoo": "orm",
    "afaan oromo": "orm",
    "ti": "tir", "tir": "tir", "tigrinya": "tir", "tigrigna": "tir", "ትግርኛ": "tir",
}
DEFAULT = "amh"
_PLACEHOLDER = re.compile("⁇\\d+")


def normalise(value: str | None) -> str:
    """A language as the caller wrote it -> ISO 639-3. Empty means Amharic.
    Raises ValueError for one we do not know, so the caller can say which."""
    v = (value or "").strip().lower().replace("_", " ")
    if not v:
        return DEFAULT
    if v in ALIASES:
        return ALIASES[v]
    raise ValueError(v)


@dataclass
class LangModel:
    code: str
    name: str
    model: Any
    proc: Any
    decoder: Any = None
    beam: int = 64
    blank: int = 0
    fold_cols: list[int] | None = None
    tag: str = ""
    device: str = "cpu"
    #: How serve.cut_points cuts this language's audio; None means the Amharic default.
    chunk_seconds: float | None = None
    chunk_slack: float | None = None
    cut_valid: bool = False

    def info(self) -> dict:
        return {"model": self.name, "decoder": "lm" if self.decoder is not None else "greedy",
                "chunk_seconds": self.chunk_seconds}


_MODELS: dict[str, LangModel] = {}


def get(code: str) -> LangModel | None:
    return _MODELS.get(code)


def loaded() -> dict[str, dict]:
    return {c: m.info() for c, m in _MODELS.items()}


def _config() -> list[tuple[str, str, str]]:
    out = []
    for item in os.environ.get("LANG_MODELS", "").split(";"):
        item = item.strip()
        if not item or "=" not in item:
            continue
        code, rest = item.split("=", 1)
        folder, _, name = rest.partition("|")
        out.append((code.strip(), folder.strip(), name.strip() or f"hohe-asr-{code.strip()}"))
    return out


def _labels(folder: str) -> tuple[list[str], int]:
    """pyctcdecode labels, as lm.py builds them: the blank is "", "|" is a
    space, single characters are themselves, tags keep their names, and
    everything else gets a unique placeholder that is stripped afterwards."""
    vocab = json.load(open(os.path.join(folder, "vocab.json")))
    if all(isinstance(v, dict) for v in vocab.values()):
        vocab = next(iter(vocab.values()))
    tok = json.load(open(os.path.join(folder, "tokenizer_config.json")))
    pad_id = vocab[tok.get("pad_token", "[PAD]")]
    labels = [f"⁇{i}" for i in range(max(vocab.values()) + 1)]
    for t, i in vocab.items():
        if i == pad_id:
            labels[i] = ""
        elif t == "|":
            labels[i] = " "
        elif len(t) == 1:
            labels[i] = t
        elif t.startswith("[") and t.endswith("]") and t not in ("[PAD]", "[UNK]"):
            labels[i] = t
    # <s> and </s> sit in added_tokens.json, so the logits are wider than vocab.json.
    width = json.load(open(os.path.join(folder, "config.json")))["vocab_size"]
    labels += [f"⁇{i}" for i in range(len(labels), width)]
    assert len(set(labels)) == len(labels), "labels are not unique"
    return labels, pad_id


def _fold_cols(labels: list[str], blank: int) -> list[int]:
    keep = {"'"}
    return [i for i, lab in enumerate(labels) if i != blank and lab != " " and (
        (len(lab) == 1 and not lab.isalnum() and lab not in keep)
        or lab.startswith("[") or lab.startswith("⁇"))]


def _load_one(code: str, folder: str, name: str, device: str, int8: bool) -> LangModel:
    from transformers import AutoModelForCTC, AutoProcessor
    t = time.time()
    proc = AutoProcessor.from_pretrained(folder)
    dtype = torch.float16 if device == "cuda" else torch.float32
    m = AutoModelForCTC.from_pretrained(folder, torch_dtype=dtype, low_cpu_mem_usage=True).to(device).eval()
    if device == "cpu" and int8:
        # In place: the copy quantize_dynamic makes by default would hold a
        # second 2.4 GB of fp32 weights on a machine that already carries
        # Amharic, translation and the romanized converter.
        m = torch.ao.quantization.quantize_dynamic(m, {torch.nn.Linear}, dtype=torch.qint8, inplace=True)
    lm = LangModel(code=code, name=name, model=m, proc=proc, tag=f"[{code.upper()}]", device=device)
    dec_path = os.path.join(folder, "decoder.json")
    cfg = json.load(open(dec_path)) if os.path.exists(dec_path) else {}
    # decoder.override.json is ours (hohe-serve decoders/<code>.json, copied in by
    # user_data): serving settings measured after the release, kept out of the
    # release folder so the published files stay as published.
    over = os.path.join(folder, "decoder.override.json")
    if os.path.exists(over):
        cfg = {**cfg, **json.load(open(over))}
    if cfg.get("chunk_seconds") is not None:
        lm.chunk_seconds = float(cfg["chunk_seconds"])
        lm.chunk_slack = float(cfg.get("chunk_slack", 2.5))
        lm.cut_valid = cfg.get("cut_smoothing") == "valid"
    if cfg.get("decoder"):
        if cfg.get("decoder") != "pyctcdecode":
            raise RuntimeError(f"{dec_path}: unknown decoder {cfg.get('decoder')!r}")
        from pyctcdecode import build_ctcdecoder
        labels, blank = _labels(folder)
        unigrams = None
        if cfg.get("unigrams"):
            with open(os.path.join(folder, cfg["unigrams"])) as f:
                unigrams = [x.strip() for x in f if x.strip()]
        lm.decoder = build_ctcdecoder(labels, os.path.join(folder, cfg["lm"]), unigrams=unigrams,
                                      alpha=float(cfg.get("alpha", 0.5)), beta=float(cfg.get("beta", 1.0)))
        lm.beam = int(cfg.get("beam_width", 64))
        lm.blank, lm.fold_cols = blank, _fold_cols(labels, blank)
    log.info("%s ready (%s, %s, chunks %s s) in %.1fs", code, name, "lm" if lm.decoder is not None else "greedy",
             lm.chunk_seconds or "default", time.time() - t)
    return lm


def load_all(device: str, int8: bool) -> None:
    for code, folder, name in _config():
        try:
            _MODELS[code] = _load_one(code, folder, name, device, int8)
        except Exception:  # noqa: BLE001
            log.exception("could not load %s from %s; serving without it", code, folder)
        finally:
            # Hand the freed fp32 weights back to the system, so the resident
            # size reflects what is actually in use.
            try:
                ctypes.CDLL("libc.so.6").malloc_trim(0)
            except OSError:
                pass


@torch.inference_mode()
def run_piece(lm: LangModel, audio: np.ndarray) -> str:
    """One piece of audio to text in this language."""
    device = lm.device
    x = lm.proc(audio, sampling_rate=SR, return_tensors="pt")
    key = "input_features" if "input_features" in x else "input_values"
    kw = {"attention_mask": x["attention_mask"].to(device)} if "attention_mask" in x else {}
    dtype = torch.float16 if device == "cuda" else torch.float32
    logits = lm.model(x[key].to(device, dtype), **kw).logits[0].float()
    if lm.decoder is None:
        text = lm.proc.batch_decode(logits.argmax(-1)[None].cpu().numpy())[0]
        return text.replace(lm.tag, "").strip()
    lp = torch.log_softmax(logits, -1).cpu().numpy()
    cols = lm.fold_cols
    if cols:
        lp[:, lm.blank] = np.logaddexp(lp[:, lm.blank], np.logaddexp.reduce(lp[:, cols], axis=1))
        lp[:, cols] = -1e4
    return _PLACEHOLDER.sub("", lm.decoder.decode(lp, beam_width=lm.beam)).strip()
