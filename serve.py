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
its quietest moments into pieces of about ten seconds, transcribe them in
order, and send the transcript so far after each one. On a short voice note
that is one piece and the text arrives at once. On a two minute one the text
grows in front of the person every few seconds, which is what we wanted, and
because the cuts land in silence rather than mid word, nothing is mangled at
the seams and no overlap has to be stitched back together.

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
import romanized
import sensitive

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("serve")

MODEL_DIR = os.environ.get("MODEL_DIR", "/model")
SECRET = os.environ.get("ASR_SECRET", "").strip()
MAX_SECONDS = float(os.environ.get("MAX_SECONDS", "180"))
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

#: On CPU, two slots is the measured sweet spot (see the table above).
#:
#: On a GPU the number means something different. There the batcher below is
#: the real admission control, and a slot only bounds how much decoded audio is
#: resident, so it is deliberately generous: throttling to two would starve the
#: batcher of the concurrency it exists to exploit.
_DEFAULT_CONCURRENCY = 32 if _device == "cuda" else 2
CONCURRENCY = max(1, int(os.environ.get("CONCURRENCY", str(_DEFAULT_CONCURRENCY))))

#: Torch threads per slot, so the slots add up to the cores we actually have.
#: Without this torch takes every core for every request and two in flight are
#: slower than two in sequence, which is the trap the old lock avoided by
#: refusing to try.
_cores = os.cpu_count() or 1
_split = max(1, _cores // CONCURRENCY) if _device == "cpu" else _cores
TORCH_THREADS = max(1, int(os.environ.get("TORCH_THREADS", str(_split))))

#: Admission, not mutual exclusion. A clip waits here when every slot is busy.
_slots = asyncio.Semaphore(CONCURRENCY)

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

app = FastAPI(title="Hohe ASR")
_model = None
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
        log.info("%d slot(s) x %d torch thread(s) on %d core(s)",
                 CONCURRENCY, TORCH_THREADS, _cores)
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


async def transcribe_piece(audio: np.ndarray) -> str:
    """One chunk to text, batched or not depending on the hardware."""
    if _batch_queue is None:
        return await asyncio.to_thread(run_piece, audio)
    fut: asyncio.Future[str] = asyncio.get_running_loop().create_future()
    await _batch_queue.put((audio, fut))
    return await fut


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
        offset = int(a / SR * 1000)
        for w in align_piece(audio[a:b]):
            w["startMs"] += offset
            w["endMs"] += offset
            out.append(w)
    return out


async def transcribe_stream(audio: np.ndarray, lang: str = langs.DEFAULT) -> AsyncIterator[bytes]:
    started = time.monotonic()
    seconds = len(audio) / SR
    said: list[str] = []
    extra = langs.get(lang) if lang != langs.DEFAULT else None
    cuts = (cut_points(audio, extra.chunk_seconds, extra.chunk_slack, extra.cut_valid) if extra is not None
            else cut_points(audio))
    for a, b in cuts:
        # Amharic goes the way it always has (batched on a GPU). Another
        # language has its own model and decoder, one piece at a time.
        piece = (await asyncio.to_thread(langs.run_piece, extra, audio[a:b]) if extra is not None
                 else await transcribe_piece(audio[a:b]))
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

    The metered API keeps its per-request cap in the price list, where it can be
    changed without a deploy, and sends it here because this is the only place
    that knows how long a recording is before deciding to transcribe it. The
    caller can only ever ask for LESS than MAX_SECONDS: a header that could
    raise the machine's own limit would make MAX_SECONDS advice rather than a
    limit, and the point of it is to bound what one request can cost us.

    A malformed header is ignored rather than rejected. It arrives from our own
    caller, not from the public, and failing a transcription because a limit
    header was mistyped trades a working request for a pointless error.
    """
    if not header:
        return MAX_SECONDS
    try:
        asked = float(header)
    except ValueError:
        log.warning("ignoring unparseable x-max-seconds: %r", header)
        return MAX_SECONDS
    if asked <= 0:
        return MAX_SECONDS
    return min(asked, MAX_SECONDS)


def pick_language(header: str | None, field: str | None) -> str:
    """`x-language` header or a `language` form field; empty means Amharic.
    om, orm, oromo and "afaan oromoo" all mean Afaan Oromoo."""
    try:
        lang = langs.normalise(header or field)
    except ValueError as exc:
        raise HTTPException(422, f"unknown language {str(exc)!r}; use am (Amharic) or om (Afaan Oromoo)")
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
async def words(request: Request, x_asr_secret: str | None = Header(default=None)):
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
    if seconds > MAX_SECONDS:
        raise HTTPException(422, f"longer than {MAX_SECONDS:.0f} seconds")
    if len(samples) < SR * 0.2:
        raise HTTPException(422, "too short to be speech")

    started = time.monotonic()
    async with _slots:  # one of CONCURRENCY slots on this machine
        found = await asyncio.to_thread(align, samples)
    return {"words": found, "durationMs": int(seconds * 1000),
            "computeMs": int((time.monotonic() - started) * 1000)}


@app.get("/health")
async def health():
    """Open on purpose: the load balancer asks this and cannot send a header.

    It gives away nothing except that a model is loaded, and the security group
    already means only the bot can reach this port at all.
    """
    if _model is None:
        raise HTTPException(503, "still loading")
    # `busy` is kept for the callers that already read it: it now means "no
    # free slot", which is what it always meant when there was only one.
    return {"ok": True, "device": _device, "busy": _slots.locked(),
            "capacity": CONCURRENCY, "threads_per_slot": TORCH_THREADS,
            "batch_max": BATCH_MAX,
            "model": os.environ.get("MODEL_NAME", "hohe-asr v1.0"),
            "translate": ({"device": TRANSLATE_DEVICE, "compute_type": TRANSLATE_COMPUTE_TYPE,
                           "model": TRANSLATE_MODEL_NAME,
                           "lexicon": len(lexicon._AM_EN) + len(lexicon._EN_AM)}
                          if _translator is not None else None),
            "romanized": romanized.TRANSLIT_MODEL_NAME if romanized.ready() else None,
            # Speech languages this machine transcribes, beside Amharic (`model`).
            "languages": {"amh": {"model": os.environ.get("MODEL_NAME", "hohe-asr v1.0"), "decoder": "greedy"},
                          **langs.loaded()}}


@app.on_event("startup")
async def startup() -> None:
    global _batch_queue
    if BATCH_MAX > 1:
        _batch_queue = asyncio.Queue()
        asyncio.create_task(_batcher())
        log.info("batching on: up to %d chunks per pass, %.0f ms wait",
                 BATCH_MAX, BATCH_WAIT_MS)
    await asyncio.to_thread(load)
    await asyncio.to_thread(load_translator)
    if _translator is not None:
        n = await asyncio.to_thread(lexicon.load)
        log.info("lexicon: %d exact lookups from %s", n, lexicon.LEXICON_DIR or "(none)")
    # Extra speech languages last, after everything Amharic needs is up, so a
    # slow or failed load never delays or breaks Amharic.
    await asyncio.to_thread(langs.load_all, _device, os.environ.get("INT8", "1") != "0")
    try:
        if await asyncio.to_thread(romanized.load):
            log.info("romanized converter ready (%s, %s)", romanized.TRANSLIT_DEVICE, romanized.TRANSLIT_COMPUTE_TYPE)
    except Exception:  # noqa: BLE001
        log.exception("romanized converter failed to load; romanized input is translated as typed")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8080")), log_level="info")
