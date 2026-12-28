"""Hohe ASR as a service: audio in, Amharic out, a piece at a time.

Two endpoints that matter.

    POST /words        raw 8 or 16 kHz mono int16 audio (or any file ffmpeg reads)
      -> {"words": [{"text","startMs","endMs","confidence"}, ...],
          "durationMs": 16240, "computeMs": 3310}
      Every word with when it was said, for burning captions onto video.

    POST /transcribe   multipart, field "audio", any format ffmpeg reads
      -> newline delimited JSON, one object per line:
         {"partial": "..."} while it works, then
         {"final": "...", "seconds": 12.3, "compute_ms": 4100}

Streaming without pretending. This is a CTC model, so it reads a whole piece of
audio in one pass rather than generating word by word, and there is no honest
way to emit a letter at a time. What it does instead is cut the recording at
its quietest moments into pieces of about ten seconds, transcribe them (several
at once when cores or a GPU are free), and send the transcript so far each time
the next piece in order is done. On a short voice note
that is one piece and the text arrives at once. On a two minute one the text
grows in front of the person every few seconds, which is what we wanted, and
because the cuts land in silence rather than mid word, nothing is mangled at
the seams and no overlap has to be stitched back together.

POST /english (multipart "audio") is English speech for the app interpreter, Parakeet v2 on
the CPU (english.py), loaded when ENGLISH_DIR is set. POST /english/speak (JSON text) answers
with MP3 from Kokoro-82M (english_tts.py), loaded when KOKORO_DIR is set.

A third endpoint translates, with Hohe Translate (NLLB-200 1.3B fine-tune, run
by CTranslate2). It is optional: set TRANSLATE_DIR to a CTranslate2 model folder
that holds tokenizer.json, and leave it unset to serve ASR only.

    POST /translate    JSON {"text": "...", "direction": "am->en" | "en->am" | "auto"}
      -> {"translation": "...", "direction": "am->en", "sentences": [{"source","translation"}],
          "computeMs": 420, "model": "hohe-translate v0.1"}
      Long text is split into sentences (Ethiopic full stop, question mark,
      ASCII ., ! and ?, newlines), translated as a batch and joined again.

Runs on CPU by default and uses the GPU when there is one. Which machine this
deserves is a measured question, not a taste one: see deploy/README.md.
"""
from __future__ import annotations

import asyncio
import heapq
import itertools
import json
import logging
import os
import re
import subprocess
import tempfile
import time
from typing import AsyncIterator

import numpy as np
import torch
from fastapi import Body, FastAPI, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse

import langs
import lexicon
import mtfix
import english
import english_tts
import romanized
import sensitive

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("serve")

MODEL_DIR = os.environ.get("MODEL_DIR", "/model")
SECRET = os.environ.get("ASR_SECRET", "").strip()
#: Two limits on audio length. DEFAULT_SECONDS applies when the caller says
#: nothing (the bot, the subtitle tool). MAX_SECONDS is the hard ceiling no
#: header can pass. The metered API checks each customer's own limit (180 s by
#: default, more for chosen accounts) and sends it as x-max-seconds, so it may
#: ask for more than the default, never more than the ceiling. Before 11 Dec
#: 2026 both were 180 and the header could only lower it.
MAX_SECONDS = float(os.environ.get("MAX_SECONDS", "3600"))
DEFAULT_SECONDS = min(MAX_SECONDS, float(os.environ.get("DEFAULT_SECONDS", "180")))
MAX_BYTES = int(os.environ.get("MAX_BYTES", str(25 * 1024 * 1024)))
#: About ten seconds a piece. Long enough that the model has context to work
#: with, short enough that a person watching sees movement.
CHUNK_SECONDS = float(os.environ.get("CHUNK_SECONDS", "10"))
#: How far from the ideal cut we will wander to find a quiet instant.
CHUNK_SLACK = float(os.environ.get("CHUNK_SLACK", "2.5"))
SR = 16000
#: What a client may send as raw PCM. 8 kHz is there because it halves what a
#: phone has to upload and the model was trained against phone-band audio; see
#: upsample() for the measurements.
ACCEPTED_RATES = {8000, 16000}
#: How many clips this machine transcribes at once.
#:
#: This used to be a hard one, with a lock around the whole response, and the
#: reasoning was sound as far as it went: two clips each grabbing every core
#: make both slow, because the threads fight over the same four cores and
#: neither request finishes sooner for it.
#:
#: What that missed is that the thread count is ours to set. Give each slot its
#: own share of the cores and the contention disappears, and the sweep in
#: BENCH.md says the trade is in our favour. For a five second clip:
#:
#:     slots x threads   per-clip   fleet throughput   concurrency
#:     1 x 4             0.39 s     12.8x realtime     1
#:     2 x 2             0.68 s     14.8x realtime     2
#:     4 x 1             1.16 s     17.3x realtime     4
#:
#: Two slots is the default because it doubles concurrency, adds throughput,
#: and keeps a short clip under a second. Four is there for a machine doing
#: bulk work, where nobody is watching a single response.
#:
#: The model is NOT copied per slot. One instance in eval mode under no_grad
#: has no state to mutate, so the slots share it and memory does not move.
#: That is what makes this cheap enough to default on.
#: Probed here rather than further down, because every default below depends on
#: it: the right slot count, thread split and batch size are all different on a
#: GPU, and reading this after the config would be a NameError.
_device = "cuda" if torch.cuda.is_available() else "cpu"

#: Since 11 Dec 2026 the unit of work on CPU is a PIECE (one ~10 s cut), not a
#: clip. Before, a slot took a whole clip and ran its pieces one after another,
#: so a lone three minute clip used half the machine while the other slot sat
#: idle: 177 s of audio took 58 s on a 4 vCPU box. Now every piece of every
#: clip goes through one pool of PIECE_WORKERS workers, each with TORCH_THREADS
#: threads, and a clip keeps up to PIECE_WINDOW pieces in flight. Alone, a long
#: clip fills every worker. Under load the pool is fair: a clip only asks for
#: its next piece when one finishes, and the semaphore wakes waiters in order,
#: so a short clip arriving behind a long one waits for ONE piece, not the
#: whole recording. Measured in BENCH.md (11 Dec 2026).
#:
#: CONCURRENCY is now admission only: how many clips may be decoded and waiting
#: at once, which bounds memory, not processor. It is generous for that reason.
#: On a GPU the batcher below is the real admission control, as before.
_DEFAULT_CONCURRENCY = 32 if _device == "cuda" else 8
CONCURRENCY = max(1, int(os.environ.get("CONCURRENCY", str(_DEFAULT_CONCURRENCY))))

#: Torch threads per piece. Two is the measured compromise on CPU: a single
#: short clip (one piece) still gets two cores, and a long clip gets all of
#: them through several workers. Workers x threads = the cores we have.
_cores = os.cpu_count() or 1
TORCH_THREADS = max(1, int(os.environ.get("TORCH_THREADS", str(min(2, _cores) if _device == "cpu" else _cores))))
PIECE_WORKERS = max(1, int(os.environ.get("PIECE_WORKERS", str(max(1, _cores // TORCH_THREADS)))))

#: Admission, not mutual exclusion. A clip waits here when every slot is busy.
_slots = asyncio.Semaphore(CONCURRENCY)

class PiecePool:
    """A semaphore that wakes the most deserving waiter, not the oldest.

    Priority is (pieces the clip still has to do, arrival). Shortest remaining
    first: a 10 s clip arriving behind a three minute one is served at the very
    next free worker, and among equal clips the earlier one finishes first
    rather than all of them finishing together at the end. Plain FIFO measured
    worse on both (BENCH.md, 11 Dec 2026). A long clip can be delayed by a
    stream of shorter ones, never the other way round, and the autoscaler adds
    machines under sustained load.
    """

    def __init__(self, n: int) -> None:
        self.free = n
        self.heap: list = []
        self.seq = itertools.count()

    async def acquire(self, prio: float = 0) -> None:
        if self.free > 0 and not self.heap:
            self.free -= 1
            return
        fut = asyncio.get_running_loop().create_future()
        heapq.heappush(self.heap, (prio, next(self.seq), fut))
        try:
            await fut
        except asyncio.CancelledError:
            # Handed a worker in the same instant we were cancelled: pass it on.
            if fut.done() and not fut.cancelled():
                self.release()
            raise

    def release(self) -> None:
        while self.heap:
            fut = heapq.heappop(self.heap)[2]
            if not fut.done():
                fut.set_result(None)
                return
        self.free += 1


#: The pieces in flight on this machine (CPU path).
_workers = PiecePool(PIECE_WORKERS)
_piece_pool = None  # ThreadPoolExecutor, made at startup

#: How many chunks go through the model in ONE forward pass.
#:
#: This is the knob that makes a GPU worth paying for, and it is a different
#: mechanism from CONCURRENCY above. Slots decide how many clips are in flight;
#: a batch decides how many pieces of audio share a single pass through the
#: model. On a GPU the pass is dominated by getting the weights to the compute
#: units, so eight chunks together cost barely more than one, and the card goes
#: from mostly idle to mostly busy.
#:
#: Default 1 on CPU, which keeps the old path exactly. Batching does nothing
#: for us there: four cores are already saturated by one chunk, so a batch only
#: delays the first answer. Default 8 on CUDA.
#:
#: NOTE this is NOT the continuous batching that language model servers do.
#: That exists because autoregressive generation emits one token at a time and
#: requests finish at different lengths. A CTC encoder is a single pass with a
#: known output length, so plain padded batching is the whole problem.
_DEFAULT_BATCH = 8 if _device == "cuda" else 1
BATCH_MAX = max(1, int(os.environ.get("BATCH_MAX", str(_DEFAULT_BATCH))))

#: How long the batcher waits for company before giving up and running what it
#: has. Pure added latency for the first chunk in a batch, so it is deliberately
#: shorter than the pass it is trying to fill.
BATCH_WAIT_MS = float(os.environ.get("BATCH_WAIT_MS", "15"))

#: Set up at startup when BATCH_MAX > 1. None means the direct path.
_batch_queue: "asyncio.Queue[tuple[np.ndarray, asyncio.Future[str]]] | None" = None

#: How many pieces of ONE clip may be in flight at once. Defaults to the whole
#: pool (or one full batch when batching), so an idle machine gives a lone clip
#: everything; the fairness comes from the pool, not from this cap.
PIECE_WINDOW = max(1, int(os.environ.get("PIECE_WINDOW", str(BATCH_MAX if BATCH_MAX > 1 else PIECE_WORKERS))))

#: Translation. Off unless TRANSLATE_DIR points at a CTranslate2 model folder.
#: Switching to a GPU later is configuration, not code: TRANSLATE_DEVICE=cuda and
#: TRANSLATE_COMPUTE_TYPE=float16 (the release ships a float16 build for that).
TRANSLATE_DIR = os.environ.get("TRANSLATE_DIR", "").strip()
TRANSLATE_DEVICE = os.environ.get("TRANSLATE_DEVICE", "cpu").strip() or "cpu"
TRANSLATE_COMPUTE_TYPE = os.environ.get(
    "TRANSLATE_COMPUTE_TYPE", "float16" if TRANSLATE_DEVICE == "cuda" else "int8").strip()
#: Threads for one translation. Defaults to the cores per ASR slot so a
#: translation and a transcription do not fight over the same four cores.
TRANSLATE_THREADS = max(1, int(os.environ.get("TRANSLATE_THREADS", str(max(1, (os.cpu_count() or 1) // 2)))))
TRANSLATE_MAX_CHARS = int(os.environ.get("TRANSLATE_MAX_CHARS", "5000"))
TRANSLATE_MODEL_NAME = os.environ.get("TRANSLATE_MODEL_NAME", "hohe-translate v0.1")
#: One translation at a time per machine: it already uses TRANSLATE_THREADS.
#: Decoding guards against loops, per direction, from the chrF++ runs in
#: BENCH.md (200 lines of test2000, beam 4). no_repeat_ngram_size forbids
#: repeating any n-gram of target tokens; repetition_penalty is off at 1.0; the
#: length cap is len_factor x the longest input in the batch + len_pad tokens.
#: am->en: no_repeat 4 + penalty 1.1 scored +0.7 chrF++ (the loop was seen here).
#: en->am: every guard cost 0.2 to 0.8, so it decodes as evaluated and relies on
#: mtfix.collapse_repeats afterwards.
_GUARDS = {
    "am->en": dict(no_repeat=int(os.environ.get("TRANSLATE_NO_REPEAT", "4")),
                   rep_penalty=float(os.environ.get("TRANSLATE_REP_PENALTY", "1.1")),
                   len_factor=2.0, len_pad=10),
    "en->am": dict(no_repeat=int(os.environ.get("TRANSLATE_NO_REPEAT_AM", "0")),
                   rep_penalty=float(os.environ.get("TRANSLATE_REP_PENALTY_AM", "1.0")),
                   len_factor=2.5, len_pad=20),
}
_translate_slot = asyncio.Semaphore(int(os.environ.get("TRANSLATE_CONCURRENCY", "1")))
_LANG = {"en": "eng_Latn", "am": "amh_Ethi"}

#: Amharic language-model decoding (since 27 Dec 2026, hohe-asr-amharic v0.6).
#:
#: A model folder that carries a decoder.json is decoded with pyctcdecode and
#: the KenLM n-gram it names; a folder without one (v0.5 and older) is decoded
#: greedily exactly as before, so rolling back is pointing MODEL_DIR at the old
#: folder. AMH_LM=0 forces greedy on a v0.6 folder too (the acoustic model alone).
#:
#: The recipe is the one that scored the release numbers (hohe-ml
#: tasks/asr/experiments/2026-12-27-asr-where-it-fails, lm.py decode): labels
#: from vocab.json only (blank "", "|" a space, tags by name, everything else a
#: placeholder), logits sliced to that many columns, THEN log-softmax, no
#: unigram list (E15: the list costs Amharic 1.7 WER points), beam 64.
#: /words (word timings for captions) stays greedy: timings come from frames.
AMH_LM = os.environ.get("AMH_LM", "1") != "0"
_amh_dec = None
_amh_nl = 0
_amh_beam = 64
_amh_decoder_info: dict = {"decoder": "greedy"}
#: Empty-output gate (hohe-asr-amharic v0.7-app, gate g1 of hohe-ml
#: tasks/asr/experiments/2026-12-27-asr-v07-app score_v07.py): a decoded piece
#: of 1 or 2 characters is dropped when the greedy text of the same logits is
#: also 2 characters or fewer, or its mean top-1 probability over non-blank
#: frames is under 0.9. Noise clips with any output went 59 -> 8 of 112 and no
#: app score changed. Only when decoder.json says "gate": "g1", so v0.6 and the
#: phone line decode exactly as before.
_amh_gate = ""
_PLACEHOLDER = re.compile("⁇\\d*")


def _amh_model_name() -> str:
    if os.environ.get("MODEL_NAME"):
        return os.environ["MODEL_NAME"]
    try:
        m = json.load(open(os.path.join(MODEL_DIR, "MANIFEST.json")))
        return f"{m['name']} {m['version']}"
    except Exception:  # noqa: BLE001
        return "hohe-asr v1.0"


AMH_MODEL_NAME = _amh_model_name()


def load_amh_decoder() -> None:
    global _amh_dec, _amh_nl, _amh_beam, _amh_decoder_info, _amh_gate
    path = os.path.join(MODEL_DIR, "decoder.json")
    if not os.path.exists(path):
        return
    if not AMH_LM:
        _amh_decoder_info = {"decoder": "greedy", "note": "AMH_LM=0"}
        log.info("amharic: decoder.json present but AMH_LM=0, decoding greedily")
        return
    cfg = json.load(open(path))
    if cfg.get("decoder") != "pyctcdecode":
        raise RuntimeError(f"{path}: unknown decoder {cfg.get('decoder')!r}")
    from pyctcdecode import build_ctcdecoder
    t = time.time()
    vocab = json.load(open(os.path.join(MODEL_DIR, "vocab.json")))
    pad = vocab["[PAD]"]
    labels = [f"⁇{i}" for i in range(max(vocab.values()) + 1)]
    for tok, i in vocab.items():
        if i == pad:
            labels[i] = ""
        elif tok == "|":
            labels[i] = " "
        elif len(tok) == 1:
            labels[i] = tok
        elif tok.startswith("[") and tok.endswith("]") and tok not in ("[PAD]", "[UNK]"):
            labels[i] = tok
    assert len(set(labels)) == len(labels), "labels are not unique"
    unigrams = None
    if cfg.get("unigrams"):
        with open(os.path.join(MODEL_DIR, cfg["unigrams"])) as f:
            unigrams = [x.strip() for x in f if x.strip()]
    alpha, beta = float(cfg.get("alpha", 0.5)), float(cfg.get("beta", 1.0))
    _amh_dec = build_ctcdecoder(labels, os.path.join(MODEL_DIR, cfg["lm"]), unigrams=unigrams, alpha=alpha, beta=beta)
    _amh_nl = len(labels)
    _amh_beam = int(cfg.get("beam_width", 64))
    _amh_gate = cfg.get("gate") or ""
    if _amh_gate not in ("", "g1"):
        raise RuntimeError(f"{path}: unknown gate {_amh_gate!r}")
    _amh_decoder_info = {"decoder": "lm", "lm": cfg["lm"], "alpha": alpha, "beta": beta, "beam": _amh_beam,
                         "unigrams": bool(unigrams), "gate": _amh_gate or None}
    log.info("amharic: lm decoder %s (alpha %s, beta %s, beam %d) in %.1fs", cfg["lm"], alpha, beta, _amh_beam,
             time.time() - t)


def _amh_clean(text: str) -> str:
    return " ".join(_PLACEHOLDER.sub("", text).replace("[AMH]", "").split())


def amh_logprobs(row: "torch.Tensor") -> np.ndarray:
    """One piece's logits [frames, vocab] -> what the LM decoder reads."""
    return torch.log_softmax(row[:, :_amh_nl].float(), -1).cpu().numpy()


def _amh_gated(text: str, lp: np.ndarray) -> str:
    """Gate g1 (see _amh_gate). lp is log-softmax, so exp gives probabilities."""
    n = len(text.replace(" ", ""))
    if not (0 < n <= 2):
        return text
    am = lp.argmax(-1)
    greedy = _amh_clean(_proc.batch_decode(am[None])[0])
    if len(greedy.replace(" ", "")) <= 2:
        return ""
    nb = am != _proc.tokenizer.pad_token_id
    mp = float(np.exp(lp.max(-1)[nb]).mean()) if nb.any() else 1.0
    return "" if mp < 0.9 else text


def amh_decode_lp(lp: np.ndarray) -> str:
    try:
        text = _amh_clean(_amh_dec.decode(lp, beam_width=_amh_beam))
        return _amh_gated(text, lp) if _amh_gate else text
    except Exception:  # noqa: BLE001
        # A decoder fault must never cost the caller the transcript.
        log.exception("lm decode failed; greedy for this piece")
        return _amh_clean(_proc.batch_decode(lp.argmax(-1)[None])[0])


def _frames(x, logits: "torch.Tensor", i: int) -> int:
    """Real (unpadded) output frames of row i of a padded batch."""
    m = x.get("attention_mask") if hasattr(x, "get") else None
    if m is None:
        return logits.shape[1]
    n = int(m[i].sum())
    if m.shape[1] != logits.shape[1]:
        n = int(round(n * logits.shape[1] / m.shape[1]))
    return max(1, min(n, logits.shape[1]))


app = FastAPI(title="Hohe ASR")
_model = None
#: True once the model has run once. /health waits for it, so the load
#: balancer never sends a customer to a machine that is still warming up.
_ready = False
_proc = None
_translator = None
_tr_tok = None


def load() -> None:
    global _model, _proc
    from transformers import AutoModelForCTC, AutoProcessor
    t = time.time()
    if _device == "cpu":
        # Per slot, not per machine. Must be set before the first forward pass;
        # torch latches the value into its thread pool and later changes are
        # ignored without saying so.
        torch.set_num_threads(TORCH_THREADS)
        log.info("%d piece worker(s) x %d torch thread(s) on %d core(s), %d clip slot(s), window %d",
                 PIECE_WORKERS, TORCH_THREADS, _cores, CONCURRENCY, PIECE_WINDOW)
    _proc = AutoProcessor.from_pretrained(MODEL_DIR)
    dtype = torch.float16 if _device == "cuda" else torch.float32
    m = AutoModelForCTC.from_pretrained(MODEL_DIR, torch_dtype=dtype).to(_device).eval()
    if _device == "cpu" and os.environ.get("INT8", "1") != "0":
        # int8 on the linear layers, where nearly all the time goes. No
        # calibration data and no export step, so it cannot drift from the
        # weights that were evaluated.
        try:
            m = torch.ao.quantization.quantize_dynamic(m, {torch.nn.Linear}, dtype=torch.qint8)
            log.info("quantised to int8 for cpu")
        except Exception:  # noqa: BLE001
            log.exception("int8 quantisation failed; staying at fp32")
    _model = m
    log.info("model ready on %s in %.1fs", _device, time.time() - t)


def warm_up() -> None:
    """One pass through the model before /health says yes.

    On the T4 the first real request after boot took 45 s (CUDA kernels built
    on first use) and the second 0.15 s; that first request was a customer's.
    A batch of two different lengths also warms the padded batch path. Cheap on
    CPU, so done there too.
    """
    global _ready
    t = time.time()
    rng = np.random.default_rng(0)
    run_piece((rng.standard_normal(SR * 10) * 0.05).astype(np.float32))
    if BATCH_MAX > 1:
        for out in run_batch([(rng.standard_normal(SR * n) * 0.05).astype(np.float32) for n in (8, 12)]):
            if isinstance(out, np.ndarray):
                amh_decode_lp(out)
    _ready = True
    log.info("warmed up in %.1fs", time.time() - t)


def load_translator() -> None:
    """Load the CTranslate2 model and its tokenizer.json, if configured."""
    global _translator, _tr_tok
    if not TRANSLATE_DIR:
        return
    import ctranslate2
    from tokenizers import Tokenizer
    t = time.time()
    _tr_tok = Tokenizer.from_file(os.path.join(TRANSLATE_DIR, "tokenizer.json"))
    kw = {"inter_threads": 1}
    if TRANSLATE_DEVICE == "cpu":
        kw["intra_threads"] = TRANSLATE_THREADS
    _translator = ctranslate2.Translator(TRANSLATE_DIR, device=TRANSLATE_DEVICE,
                                         compute_type=TRANSLATE_COMPUTE_TYPE, **kw)
    log.info("translator ready on %s (%s) in %.1fs", TRANSLATE_DEVICE, TRANSLATE_COMPUTE_TYPE, time.time() - t)


_WS = re.compile(r"\s+")
#: Sentence ends: the Ethiopic full stop and question mark, and ASCII ? and !,
#: with or without a following space; and an ASCII full stop only before a
#: space, so "3.5" and "e.g.x" are left alone.
_SENT_END = re.compile(r"(?<=[።፧?!])\s*|(?<=\.)\s+")
_CLAUSE_END = re.compile(r"(?<=[፣፤,;])\s*")
#: Training pairs were short subtitle-like lines; very long runs get cut at a
#: comma before the 256 token input limit silently truncates them.
_MAX_SENT_CHARS = 400


def split_sentences(text: str) -> list[list[str]]:
    """Paragraphs (by newline) of sentences. Empty pieces are dropped."""
    import unicodedata
    paras = []
    for line in unicodedata.normalize("NFC", text).split("\n"):
        sents = []
        for piece in _SENT_END.split(line):
            piece = _WS.sub(" ", piece).strip()
            if not piece:
                continue
            if len(piece) > _MAX_SENT_CHARS:
                buf = ""
                for c in _CLAUSE_END.split(piece):
                    if buf and len(buf) + len(c) > _MAX_SENT_CHARS:
                        sents.append(buf.strip())
                        buf = ""
                    buf += (" " if buf else "") + c.strip()
                if buf.strip():
                    sents.append(buf.strip())
            else:
                sents.append(piece)
        paras.append(sents)
    return paras


def detect_direction(text: str) -> str:
    ethiopic = sum(1 for ch in text if "\u1200" <= ch <= "\u139f" or "\u2d80" <= ch <= "\u2ddf")
    letters = sum(1 for ch in text if ch.isalpha())
    return "am->en" if letters and ethiopic / letters >= 0.3 else "en->am"


def parse_direction(value: str | None, text: str) -> str:
    v = re.sub(r"\s*(?:->|=>|>|-|2|_to_)\s*", "->", (value or "auto").strip().lower())
    if v in ("auto", ""):
        return detect_direction(text)
    if v in ("am->en", "en->am"):
        return v
    raise HTTPException(422, 'direction must be "am->en", "en->am" or "auto"')


def run_translate(sentences: list[str], direction: str, **opts) -> list[str]:
    """What the evaluation did: NFC and spaces collapsed, language tag then text
    then </s>, input cut at 256 tokens, beam 4, output cap 2.5x input + 20."""
    src, tgt = (_LANG[x] for x in direction.split("->"))
    batch = []
    for s in sentences:
        ids = _tr_tok.encode(s, add_special_tokens=False).tokens[:254]
        batch.append([src] + ids + ["</s>"])
    g = {**_GUARDS[direction], **opts}
    cap = min(300, int(max(len(b) for b in batch) * g["len_factor"]) + g["len_pad"])
    results = _translator.translate_batch(batch, target_prefix=[[tgt]] * len(batch), beam_size=4,
                                          max_decoding_length=cap, max_batch_size=16,
                                          no_repeat_ngram_size=g["no_repeat"],
                                          repetition_penalty=g["rep_penalty"])
    out = []
    for r in results:
        toks = r.hypotheses[0]
        if toks and toks[0] == tgt:
            toks = toks[1:]
        ids = [_tr_tok.token_to_id(t) for t in toks]
        out.append(_tr_tok.decode([i for i in ids if i is not None], skip_special_tokens=True).strip())
    return out


@app.post("/translate")
async def translate(body: dict = Body(...), x_asr_secret: str | None = Header(default=None)):
    """Text in, translation out. Amharic to English or English to Amharic."""
    check(x_asr_secret)
    if _translator is None:
        raise HTTPException(503, "translation is not loaded on this machine")
    text = body.get("text")
    if not isinstance(text, str) or not text.strip():
        raise HTTPException(400, "send {\"text\": \"...\", \"direction\": \"am->en\"}")
    if len(text) > TRANSLATE_MAX_CHARS:
        raise HTTPException(413, f"longer than {TRANSLATE_MAX_CHARS} characters")
    original = text
    text, hint = mtfix.strip_instruction(text)
    asked = (body.get("direction") or "auto").strip().lower()
    direction = parse_direction(hint if asked in ("auto", "") and hint else body.get("direction"), text)
    started = time.monotonic()
    # Amharic typed in Latin letters: read it into Fidel first, then translate
    # am->en. Explicit am->en (or an instruction hint) on Latin text always
    # converts; auto converts when romanized.looks_romanized says so; en->am never.
    roman_in, fidel, roman_ms = False, None, 0
    latin = not romanized._ETHIOPIC.search(text)
    if romanized.ready() and latin and (direction == "am->en" or (
            asked in ("auto", "") and not hint and romanized.looks_romanized(text))):
        async with _translate_slot:
            fid, roman_ms = await asyncio.to_thread(romanized.to_fidel, text)
        letters = sum(ch.isalpha() for ch in fid)
        if letters and len(romanized._ETHIOPIC.findall(fid)) / letters >= 0.3:
            roman_in, fidel, text, direction = True, fid, fid, "am->en"
    paras = split_sentences(text)
    flat = [s for p in paras for s in p]
    if not flat:
        raise HTTPException(400, "no text")
    src_in = [romanized.fold_homophones(x) for x in flat] if (
        romanized.HOMOPHONE_FOLD and direction == "am->en") else flat
    # Whole sentences that are a known proverb or greeting skip the model.
    hits = [lexicon.lookup(x, direction) for x in flat]
    todo = [i for i, h in enumerate(hits) if h is None]
    model_out: list[str] = []
    if todo:
        async with _translate_slot:
            model_out = await asyncio.to_thread(run_translate, [src_in[i] for i in todo], direction)
    done = [h[0] if h else "" for h in hits]
    for i, t in zip(todo, model_out):
        done[i] = mtfix.collapse_repeats(t)
    notes: list[str] = []
    for i, (src_s, t) in enumerate(zip(flat, done)):
        done[i], added = mtfix.annotate(src_s, t, direction)
        notes += added
    it = iter(done)
    lines = [" ".join(next(it) for _ in p) for p in paras]
    return {"translation": "\n".join(lines).strip(), "direction": direction,
            "sentences": [{"source": s, "translation": t, **({"lookup": h[1]} if h else {})}
                          for s, t, h in zip(flat, done, hits)],
            "computeMs": int((time.monotonic() - started) * 1000), "model": TRANSLATE_MODEL_NAME,
            "stripped": text != original.strip() and not roman_in, "converted": notes,
            "sensitive": sensitive.sensitive(text, *lines),
            "romanized_input": roman_in, "fidel": fidel, "romanizedMs": roman_ms}


@app.post("/romanized-to-fidel")
async def romanized_to_fidel(body: dict = Body(...), x_asr_secret: str | None = Header(default=None)):
    """Amharic typed in Latin letters -> Fidel ("endet neh" -> "እንዴት ነህ").
    English words stay in Latin. `looks_romanized` is the detector's opinion of
    the input, for callers (the chat model) that want to decide for themselves."""
    check(x_asr_secret)
    if not romanized.ready():
        raise HTTPException(503, "romanized converter is not loaded on this machine")
    text = body.get("text")
    if not isinstance(text, str) or not text.strip():
        raise HTTPException(400, 'send {"text": "endet neh"}')
    if len(text) > TRANSLATE_MAX_CHARS:
        raise HTTPException(413, f"longer than {TRANSLATE_MAX_CHARS} characters")
    looks = romanized.looks_romanized(text)
    async with _translate_slot:
        fid, ms = await asyncio.to_thread(romanized.to_fidel, text)
    return {"fidel": fid, "looks_romanized": looks, "computeMs": ms, "model": romanized.TRANSLIT_MODEL_NAME}


def decode_audio(raw: bytes) -> np.ndarray:
    """Whatever arrived into 16 kHz mono float32. ffmpeg knows every format.

    Through a real file, not a pipe. An .ogg voice note streams happily from
    stdin, but mp4 and m4a keep their index in a place ffmpeg has to seek to,
    and a pipe cannot seek: it fails with "partial file" on a file that is
    perfectly intact. Every audio file somebody forwards rather than records
    is one of those, which is how this reached production and failed one clip
    in twenty before anybody noticed.
    """
    with tempfile.NamedTemporaryFile(suffix=".bin") as f:
        f.write(raw)
        f.flush()
        p = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", f.name, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
            capture_output=True)
    if p.returncode != 0 or not p.stdout:
        raise HTTPException(415, f"could not read that audio: {p.stderr.decode()[:200]}")
    return np.frombuffer(p.stdout, dtype=np.float32).copy()


def upsample(raw: bytes, rate: int) -> bytes:
    """Narrowband audio up to the rate the model expects.

    8 kHz is accepted, and preferred from a browser, for a reason that is
    about bandwidth rather than audio. Raw 16 kHz 16-bit is 256 kbit/s, and a
    TikTok video is compressed to roughly 280, so sending 16 kHz audio beside
    the video very nearly doubles what goes up a connection: measured, the
    audio for a 126 second clip was 0.92 of the video's own size. At 8 kHz it
    is under half, which is what makes transcribing while the video uploads
    worth doing at all.

    The accuracy cost is measured rather than assumed. 30% of wideband clips
    in training were passed through an 8 kHz A-law telephone round trip, and
    the published model loses +0.0038 CER on phone-band audio against +0.0113
    for the model before it. Narrow audio is a case it was built for.

    ffmpeg does the resampling rather than a line of numpy, because a naive
    2x interpolation leaves imaging artefacts above 4 kHz, and ffmpeg is what
    produced the training augmentation in the first place. Raw PCM has no
    index to seek to, so a pipe is safe here in a way it is not for mp4.
    """
    p = subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "s16le", "-ar", str(rate), "-ac", "1",
         "-i", "pipe:0", "-ar", str(SR), "-ac", "1", "-f", "s16le", "-"],
        input=raw, capture_output=True)
    if p.returncode != 0 or not p.stdout:
        raise HTTPException(415, f"could not resample: {p.stderr.decode()[:200]}")
    return p.stdout


def cut_points(audio: np.ndarray, chunk: float | None = None, slack_s: float | None = None,
               valid: bool = False) -> list[tuple[int, int]]:
    """Pieces of about CHUNK_SECONDS, each ending at a quiet instant.

    Loud, processed audio has no true silence, so this does not look for a
    threshold. It takes the quietest window near where the cut wants to be,
    which is the same idea the TikTok segmenter arrived at after a threshold
    found no pauses at all in loudness-processed video.

    Amharic calls this with the defaults, exactly as before. Another language
    may set its own chunk, slack and `valid` in its decoder.json (langs.py).
    valid=True smooths with mode="valid": mode="same" pads the search window
    with zeros, so its first and last 25 ms always look quieter than they are
    and the cut drifts to ideal - slack or ideal + slack unless a real pause is
    clearly quieter (ml/tasks/asr/experiments/2026-11-30-orm-long-decode).
    """
    chunk = CHUNK_SECONDS if chunk is None else chunk
    slack_s = CHUNK_SLACK if slack_s is None else slack_s
    n = len(audio)
    step, slack = int(chunk * SR), int(slack_s * SR)
    if n <= (chunk + slack_s) * SR:
        return [(0, n)]
    win = int(0.05 * SR)
    energy = np.abs(audio)
    pieces, start = [], 0
    while n - start > (chunk + slack_s) * SR:
        ideal = start + step
        lo, hi = max(start + win, ideal - slack), min(n - win, ideal + slack)
        window = energy[lo:hi]
        # Mean over a short window rather than a single sample: one quiet
        # sample happens inside every vowel.
        if valid and len(window) > win:
            smooth = np.convolve(window, np.ones(win) / win, mode="valid")
            cut = lo + win // 2 + int(np.argmin(smooth))
        else:
            smooth = np.convolve(window, np.ones(win) / win, mode="same") if len(window) > win else window
            cut = lo + int(np.argmin(smooth)) if len(smooth) else ideal
        pieces.append((start, cut))
        start = cut
    pieces.append((start, n))
    return pieces


@torch.inference_mode()
def run_piece(audio: np.ndarray) -> str:
    x = _proc(audio, sampling_rate=SR, return_tensors="pt")
    key = "input_features" if "input_features" in x else "input_values"
    kw = {"attention_mask": x["attention_mask"].to(_device)} if "attention_mask" in x else {}
    dtype = torch.float16 if _device == "cuda" else torch.float32
    logits = _model(x[key].to(_device, dtype), **kw).logits
    if _amh_dec is not None:
        return amh_decode_lp(amh_logprobs(logits[0]))
    text = _proc.batch_decode(logits.argmax(-1).cpu().numpy())[0]
    # The model writes a language tag at the start of its output. Nobody wants
    # to read it and every downstream user would have to strip it themselves.
    return text.replace("[AMH]", "").strip()


@torch.inference_mode()
def run_batch(audios: list[np.ndarray]) -> list[str]:
    """Several pieces of audio through the model in one pass.

    The processor pads them to the longest and hands back the attention mask
    that tells the encoder which frames are real. That mask is the whole
    correctness argument: without it the padding is indistinguishable from
    silence the speaker actually produced, and a short clip batched beside a
    long one would decode differently than it does alone.

    Which is a property worth testing rather than trusting. `batch_check.py`
    transcribes the same clips batched and singly and compares, because a
    batching bug does not crash, it quietly changes transcripts.
    """
    x = _proc(audios, sampling_rate=SR, return_tensors="pt", padding=True)
    key = "input_features" if "input_features" in x else "input_values"
    kw = {"attention_mask": x["attention_mask"].to(_device)} if "attention_mask" in x else {}
    dtype = torch.float16 if _device == "cuda" else torch.float32
    logits = _model(x[key].to(_device, dtype), **kw).logits
    if _amh_dec is not None:
        # Log-probabilities, not text: the beam search runs in the caller's
        # thread (transcribe_piece), so the batcher is free for the next pass.
        return [amh_logprobs(logits[i, :_frames(x, logits, i)]) for i in range(len(audios))]
    texts = _proc.batch_decode(logits.argmax(-1).cpu().numpy())
    return [t.replace("[AMH]", "").strip() for t in texts]


async def _batcher() -> None:
    """Collects chunks from concurrent requests and runs them together.

    One of these runs for the life of the process. It takes the first chunk
    that arrives, then keeps taking for up to BATCH_WAIT_MS or until the batch
    is full, whichever comes first, and runs the lot in one pass.

    The wait is what makes it work under load and harmless when idle: with one
    caller the queue is empty, the wait expires, and the batch of one runs
    immediately. Nobody pays for batching that did not happen.
    """
    assert _batch_queue is not None
    loop = asyncio.get_running_loop()
    while True:
        first = await _batch_queue.get()
        batch = [first]
        deadline = loop.time() + BATCH_WAIT_MS / 1000.0
        while len(batch) < BATCH_MAX:
            left = deadline - loop.time()
            if left <= 0:
                break
            try:
                batch.append(await asyncio.wait_for(_batch_queue.get(), left))
            except asyncio.TimeoutError:
                break

        try:
            texts = await asyncio.to_thread(run_batch, [a for a, _ in batch])
        except Exception as exc:  # noqa: BLE001
            # One bad chunk must not take down the batcher and strand every
            # other caller waiting on it. Fail the whole batch and carry on.
            log.exception("batch of %d failed", len(batch))
            for _, fut in batch:
                if not fut.done():
                    fut.set_exception(exc)
            continue

        for (_, fut), text in zip(batch, texts):
            if not fut.done():
                fut.set_result(text)


async def on_worker(fn, *args, prio: float = 0):
    """Run one piece of model work on the shared pool, waiting for a free worker.

    The worker is handed back when the THREAD finishes, not when the caller
    stops waiting. A client that hangs up mid-clip cancels this coroutine, but a
    forward pass cannot be interrupted, and releasing early would let the next
    piece start on cores that are still busy.
    """
    await _workers.acquire(prio)
    loop = asyncio.get_running_loop()
    try:
        cf = _piece_pool.submit(fn, *args)
    except BaseException:
        _workers.release()
        raise
    cf.add_done_callback(lambda _: loop.call_soon_threadsafe(_workers.release))
    return await asyncio.wrap_future(cf)


async def transcribe_piece(audio: np.ndarray, prio: float = 0) -> str:
    """One chunk to text, batched or not depending on the hardware."""
    if _batch_queue is None:
        return await on_worker(run_piece, audio, prio=prio)
    fut: asyncio.Future[str] = asyncio.get_running_loop().create_future()
    await _batch_queue.put((audio, fut))
    out = await fut
    if isinstance(out, np.ndarray):
        out = await asyncio.to_thread(amh_decode_lp, out)
    return out


async def in_order(jobs: list, window: int) -> AsyncIterator[tuple[int, object]]:
    """Run coroutine factories with up to `window` in flight; yield (i, result)
    strictly in index order, each as soon as it and everything before it is done.

    Order matters because the partial transcript is a prefix. Unfinished work is
    cancelled if the caller stops early (client gone, or an error).
    """
    n = len(jobs)
    results: dict[int, object] = {}
    running: dict[asyncio.Task, int] = {}
    nxt = emitted = 0
    try:
        while emitted < n:
            while nxt < n and len(running) < window:
                running[asyncio.ensure_future(jobs[nxt]())] = nxt
                nxt += 1
            done, _ = await asyncio.wait(running, return_when=asyncio.FIRST_COMPLETED)
            for t in done:
                results[running.pop(t)] = t.result()
            while emitted in results:
                yield emitted, results.pop(emitted)
                emitted += 1
    finally:
        for t in running:
            t.cancel()


@torch.inference_mode()
def align_piece(audio: np.ndarray) -> list[dict]:
    """One piece of audio into words, each with when it was said.

    A CTC model emits one distribution per audio frame, so the frame where a
    character first wins is roughly the moment it was said. Collapse the runs
    and the blanks while keeping the frame index, and word boundaries are
    simply where the delimiter token falls. No forced aligner, no second
    model, no extra pass. This is the reason a CTC model suits captioning and
    an encoder-decoder one would not: the timings are a by-product of the
    transcription rather than a separate problem.

    Confidence per word is the mean of the frame probabilities that produced
    its characters, which costs one softmax over logits we already have.
    """
    x = _proc(audio, sampling_rate=SR, return_tensors="pt")
    key = "input_features" if "input_features" in x else "input_values"
    kw = {"attention_mask": x["attention_mask"].to(_device)} if "attention_mask" in x else {}
    dtype = torch.float16 if _device == "cuda" else torch.float32
    logits = _model(x[key].to(_device, dtype), **kw).logits[0].float()
    probs = torch.softmax(logits, dim=-1)
    best, ids = probs.max(dim=-1)
    ids = ids.cpu().numpy()
    best = best.cpu().numpy()

    vocab = _proc.tokenizer.get_vocab()
    inv = {i: s for s, i in vocab.items()}
    blank, delim = vocab["[PAD]"], vocab["|"]
    #: Seconds of audio per output frame, measured rather than assumed: the
    #: stack's downsampling factor is not something to hard code.
    per_frame = (len(audio) / SR) / max(1, len(ids))

    words: list[dict] = []
    chars: list[str] = []
    scores: list[float] = []
    start: float | None = None
    end = 0.0
    prev = -1

    def flush() -> None:
        nonlocal chars, scores, start
        if chars and start is not None:
            words.append({"text": "".join(chars), "startMs": int(start * 1000),
                          "endMs": int(end * 1000),
                          "confidence": round(float(sum(scores) / len(scores)), 4)})
        chars, scores, start = [], [], None

    for i, tok in enumerate(ids):
        if tok != prev:  # CTC collapses runs of the same token
            if tok != blank:
                if tok == delim:
                    flush()
                else:
                    ch = inv.get(int(tok), "")
                    if not (ch.startswith("[") and ch.endswith("]")):  # not the language tag
                        if start is None:
                            start = i * per_frame
                        chars.append(ch)
                        scores.append(float(best[i]))
                        end = (i + 1) * per_frame
        prev = tok
    flush()

    for w in words:  # a one-frame word would otherwise have no length at all
        if w["endMs"] <= w["startMs"]:
            w["endMs"] = w["startMs"] + max(1, int(per_frame * 1000))
    return words


def align(audio: np.ndarray) -> list[dict]:
    """Words with timings for a whole recording, however long.

    The encoder's attention grows with the square of the length, so a long
    clip in one pass is both slow and eventually impossible: measured, 16
    seconds runs at 4.9x realtime and 126 seconds at 1.4x. Cutting into pieces
    keeps every pass short.

    The cuts land at the quietest instant near where they want to be, so no
    word is ever split across a boundary. That means the pieces' word lists
    concatenate with nothing more than an offset: no overlap to stitch, no
    drift to accumulate.
    """
    out: list[dict] = []
    for a, b in cut_points(audio):
        out.extend(_shift(align_piece(audio[a:b]), a))
    return out


def _shift(words: list[dict], start_sample: int) -> list[dict]:
    offset = int(start_sample / SR * 1000)
    for w in words:
        w["startMs"] += offset
        w["endMs"] += offset
    return words


async def align_async(audio: np.ndarray) -> list[dict]:
    """align(), with the pieces spread over the worker pool like /transcribe."""
    cuts = cut_points(audio)
    n = len(cuts)
    jobs = [lambda a=a, b=b, i=i: on_worker(align_piece, audio[a:b], prio=n - i) for i, (a, b) in enumerate(cuts)]
    out: list[dict] = []
    async for i, words in in_order(jobs, PIECE_WORKERS):
        out.extend(_shift(words, cuts[i][0]))
    return out


async def transcribe_stream(audio: np.ndarray, lang: str = langs.DEFAULT) -> AsyncIterator[bytes]:
    started = time.monotonic()
    seconds = len(audio) / SR
    said: list[str] = []
    extra = langs.get(lang) if lang != langs.DEFAULT else None
    cuts = (cut_points(audio, extra.chunk_seconds, extra.chunk_slack, extra.cut_valid) if extra is not None
            else cut_points(audio))
    # Amharic goes the way it always has (batched on a GPU). Another language
    # has its own model and decoder; on CPU both share the worker pool.
    if extra is not None:
        jobs = [lambda a=a, b=b, i=i: on_worker(langs.run_piece, extra, audio[a:b], prio=len(cuts) - i)
                for i, (a, b) in enumerate(cuts)]
        window = PIECE_WORKERS
    else:
        jobs = [lambda a=a, b=b, i=i: transcribe_piece(audio[a:b], prio=len(cuts) - i)
                for i, (a, b) in enumerate(cuts)]
        window = PIECE_WINDOW
    async for _, piece in in_order(jobs, window):
        if piece:
            said.append(piece)
        yield json.dumps({"partial": " ".join(said)}, ensure_ascii=False).encode() + b"\n"
    yield json.dumps({"final": " ".join(said), "seconds": round(seconds, 2),
                      "compute_ms": int((time.monotonic() - started) * 1000)},
                     ensure_ascii=False).encode() + b"\n"


def check(secret: str | None) -> None:
    if SECRET and secret != SECRET:
        raise HTTPException(403, "no")


def cap_seconds(header: str | None) -> float:
    """The duration limit for this request: the caller's, or ours.

    The metered API keeps its per-request cap in the price list (with a
    per-customer override), and sends it here because this is the only place
    that knows how long a recording is before deciding to transcribe it. No
    header means DEFAULT_SECONDS. A header may ask for more than that, up to
    MAX_SECONDS and never past it: the ceiling bounds what one request can cost
    us, and only callers holding the shared secret can send headers at all.

    A malformed header is ignored rather than rejected. It arrives from our own
    caller, not from the public, and failing a transcription because a limit
    header was mistyped trades a working request for a pointless error.
    """
    if not header:
        return DEFAULT_SECONDS
    try:
        asked = float(header)
    except ValueError:
        log.warning("ignoring unparseable x-max-seconds: %r", header)
        return DEFAULT_SECONDS
    if not asked > 0:  # also catches nan
        return DEFAULT_SECONDS
    return min(asked, MAX_SECONDS)


def pick_language(header: str | None, field: str | None) -> str:
    """`x-language` header or a `language` form field; empty means Amharic.
    om, orm, oromo and "afaan oromoo" all mean Afaan Oromo; ti, tir and tigrinya mean Tigrinya."""
    try:
        lang = langs.normalise(header or field)
    except ValueError as exc:
        raise HTTPException(422, f"unknown language {str(exc)!r}; use am (Amharic), om (Afaan Oromo) or ti (Tigrinya)")
    if lang != langs.DEFAULT and langs.get(lang) is None:
        raise HTTPException(503, f"{lang} is not loaded on this machine")
    return lang


@app.post("/transcribe")
async def transcribe(audio: UploadFile, x_asr_secret: str | None = Header(default=None),
                     x_max_seconds: str | None = Header(default=None),
                     x_language: str | None = Header(default=None),
                     language: str | None = Form(default=None)):
    check(x_asr_secret)
    lang = pick_language(x_language, language)
    raw = await audio.read()
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "too big")
    samples = decode_audio(raw)
    limit = cap_seconds(x_max_seconds)
    if len(samples) / SR > limit:
        raise HTTPException(422, f"longer than {limit:.0f} seconds")
    if len(samples) < SR * 0.2:
        raise HTTPException(422, "too short to be speech")

    async def body():
        # Held for the whole response, so a slot covers one clip from first
        # chunk to last rather than being handed over mid-stream.
        async with _slots:
            async for line in transcribe_stream(samples, lang):
                yield line

    return StreamingResponse(body(), media_type="application/x-ndjson")


@app.post("/words")
async def words(request: Request, x_asr_secret: str | None = Header(default=None),
                x_max_seconds: str | None = Header(default=None)):
    """Audio in, words with timings out. The captioning endpoint.

    Takes raw 16 kHz mono signed 16-bit audio as the body, which is what a
    browser can produce from a video without encoding anything: decode the
    audio track with the Web Audio API, resample, convert to int16, send. That
    is about a fifth the size of the video and it means transcription starts
    while the video is still uploading.

    Anything else in the body is handed to ffmpeg instead, so a plain file
    still works.
    """
    check(x_asr_secret)
    raw = await request.body()
    if not raw:
        raise HTTPException(400, "no audio")
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "too big")

    if request.headers.get("x-format", "").lower() == "pcm_s16le":
        rate = int(request.headers.get("x-sample-rate", SR))
        if rate not in ACCEPTED_RATES:
            raise HTTPException(415, f"send {' or '.join(map(str, sorted(ACCEPTED_RATES)))} Hz, not {rate}")
        if int(request.headers.get("x-channels", "1")) != 1:
            raise HTTPException(415, "send mono")
        if len(raw) % 2:
            raise HTTPException(415, "truncated 16-bit audio")
        if rate != SR:
            raw = upsample(raw, rate)
        samples = (np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0)
    else:
        samples = decode_audio(raw)

    seconds = len(samples) / SR
    limit = cap_seconds(x_max_seconds)
    if seconds > limit:
        raise HTTPException(422, f"longer than {limit:.0f} seconds")
    if len(samples) < SR * 0.2:
        raise HTTPException(422, "too short to be speech")

    started = time.monotonic()
    async with _slots:  # one of CONCURRENCY slots on this machine
        found = await align_async(samples)
    return {"words": found, "durationMs": int(seconds * 1000),
            "computeMs": int((time.monotonic() - started) * 1000)}


@app.post("/english")
async def english_asr(audio: UploadFile, x_asr_secret: str | None = Header(default=None)):
    """English speech for the app interpreter (english.py): any format ffmpeg reads, up to 120 s
    -> {"text", "confidence", "seconds", "computeMs", "model"}."""
    check(x_asr_secret)
    if not english.ready():
        raise HTTPException(503, "english is not loaded on this machine")
    raw = await audio.read()
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "too big")
    samples = decode_audio(raw)
    if len(samples) / SR > 120:
        raise HTTPException(422, "longer than 120 seconds")
    if len(samples) < SR * 0.2:
        raise HTTPException(422, "too short to be speech")
    started = time.monotonic()
    out = await asyncio.to_thread(english.transcribe, samples)
    return {**out, "seconds": round(len(samples) / SR, 2),
            "computeMs": int((time.monotonic() - started) * 1000), "model": english.ENGLISH_MODEL_NAME}


@app.post("/english/speak")
async def english_speak(payload: dict = Body(...), x_asr_secret: str | None = Header(default=None)):
    """English text to speech for the app interpreter (english_tts.py, Kokoro on the CPU):
    JSON {"text", "voice"?, "speed"?} -> audio/mpeg (24 kHz mono, 64 kbit/s)."""
    check(x_asr_secret)
    if not english_tts.ready():
        raise HTTPException(503, "english speech is not loaded on this machine")
    text = str(payload.get("text", "")).strip()
    if not text:
        raise HTTPException(422, "no text")
    if len(text) > 3000:
        raise HTTPException(413, "too long")
    speed = float(payload.get("speed", 1.0))
    if not 0.7 <= speed <= 1.3:
        raise HTTPException(422, "speed 0.7 to 1.3")
    started = time.monotonic()
    audio = await asyncio.to_thread(english_tts.speak, text, payload.get("voice"), speed)
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()
    mp3 = await asyncio.to_thread(lambda: subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "s16le", "-ar", str(english_tts.SR), "-ac", "1", "-i", "-",
         "-c:a", "libmp3lame", "-b:a", "64k", "-f", "mp3", "-"],
        input=pcm, capture_output=True, check=True).stdout)
    from fastapi.responses import Response
    return Response(mp3, media_type="audio/mpeg", headers={
        "x-compute-ms": str(int((time.monotonic() - started) * 1000)),
        "x-seconds": f"{len(audio) / english_tts.SR:.2f}"})


@app.get("/health")
async def health():
    """Open on purpose: the load balancer asks this and cannot send a header.

    It gives away nothing except that a model is loaded, and the security group
    already means only the bot can reach this port at all.
    """
    if _model is None or not _ready:
        raise HTTPException(503, "still loading")
    # `busy` is kept for the callers that already read it: it now means "no
    # free slot", which is what it always meant when there was only one.
    return {"ok": True, "device": _device, "busy": _slots.locked(),
            "capacity": CONCURRENCY, "threads_per_slot": TORCH_THREADS,
            "piece_workers": PIECE_WORKERS, "piece_window": PIECE_WINDOW,
            "max_seconds": MAX_SECONDS, "default_seconds": DEFAULT_SECONDS,
            "batch_max": BATCH_MAX,
            "model": AMH_MODEL_NAME,
            "translate": ({"device": TRANSLATE_DEVICE, "compute_type": TRANSLATE_COMPUTE_TYPE,
                           "model": TRANSLATE_MODEL_NAME,
                           "lexicon": len(lexicon._AM_EN) + len(lexicon._EN_AM)}
                          if _translator is not None else None),
            "romanized": romanized.TRANSLIT_MODEL_NAME if romanized.ready() else None,
            "english": english.ENGLISH_MODEL_NAME if english.ready() else None,
            "english_tts": english_tts.KOKORO_MODEL_NAME if english_tts.ready() else None,
            # Speech languages this machine transcribes, beside Amharic (`model`).
            "languages": {"amh": {"model": AMH_MODEL_NAME, **_amh_decoder_info},
                          **langs.loaded()}}


@app.on_event("startup")
async def startup() -> None:
    global _batch_queue, _piece_pool
    from concurrent.futures import ThreadPoolExecutor
    _piece_pool = ThreadPoolExecutor(max_workers=PIECE_WORKERS, thread_name_prefix="piece")
    if BATCH_MAX > 1:
        _batch_queue = asyncio.Queue()
        asyncio.create_task(_batcher())
        log.info("batching on: up to %d chunks per pass, %.0f ms wait",
                 BATCH_MAX, BATCH_WAIT_MS)
    await asyncio.to_thread(load)
    try:
        await asyncio.to_thread(load_amh_decoder)
    except Exception as exc:  # noqa: BLE001
        # Amharic must keep answering: greedy on the same acoustic model, and /health says why.
        global _amh_decoder_info
        _amh_decoder_info = {"decoder": "greedy", "error": f"lm failed to load: {exc}"[:300]}
        log.exception("amharic lm decoder failed to load; decoding greedily")
    await asyncio.to_thread(warm_up)
    await asyncio.to_thread(load_translator)
    if _translator is not None:
        n = await asyncio.to_thread(lexicon.load)
        log.info("lexicon: %d exact lookups from %s", n, lexicon.LEXICON_DIR or "(none)")
    # Extra speech languages last, after everything Amharic needs is up, so a
    # slow or failed load never delays or breaks Amharic.
    await asyncio.to_thread(langs.load_all, _device, os.environ.get("INT8", "1") != "0")
    try:
        if await asyncio.to_thread(english.load):
            log.info("english ready (%s, %d threads)", english.ENGLISH_MODEL_NAME, english.ENGLISH_THREADS)
    except Exception:  # noqa: BLE001
        log.exception("english failed to load; /english answers 503")
    try:
        if await asyncio.to_thread(english_tts.load):
            log.info("english speech ready (%s, %d threads)", english_tts.KOKORO_MODEL_NAME,
                     english_tts.KOKORO_THREADS)
    except Exception:  # noqa: BLE001
        log.exception("english speech failed to load; /english/speak answers 503")
    try:
        if await asyncio.to_thread(romanized.load):
            log.info("romanized converter ready (%s, %s)", romanized.TRANSLIT_DEVICE, romanized.TRANSLIT_COMPUTE_TYPE)
    except Exception:  # noqa: BLE001
        log.exception("romanized converter failed to load; romanized input is translated as typed")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8080")), log_level="info")
