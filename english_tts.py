"""English speech for the Hohe app interpreter: Kokoro-82M (Apache-2.0) as ONNX on the CPU,
beside the Amharic model and Parakeet (english.py). Text to phonemes with misaki (the G2P Kokoro
was trained with), plus what misaki gets wrong for us: Ethiopian names and places.

- ETHIOPIAN: a hand-written lexicon of common names, places and words, in misaki's American
  phoneme set, added to misaki's gold dictionary.
- Words misaki does not know: capitalised words and words that read like romanised Amharic are
  spelled out letter by letter with Amharic sound rules (romanised Fidel is close to phonetic:
  every vowel is said, "e" is never silent, "sh"/"ch"/"zh"/"ny" are single sounds); anything
  else goes to espeak-ng as misaki would.

Chosen 12 Dec 2026: UTMOS 4.50 against Polly generative 4.42 (ml/tasks/asr/experiments/
2026-12-12-app-english-eval). Optional: set KOKORO_DIR to a folder with kokoro-v1.0.onnx and
voices-v1.0.bin (thewh1teagle/kokoro-onnx model-files-v1.0).
"""
from __future__ import annotations

import logging
import os
import re
import threading

import numpy as np

log = logging.getLogger("english_tts")

KOKORO_DIR = os.environ.get("KOKORO_DIR", "").strip()
KOKORO_THREADS = int(os.environ.get("KOKORO_THREADS", "2"))
KOKORO_VOICE = os.environ.get("KOKORO_VOICE", "af_heart")
KOKORO_MODEL_NAME = "kokoro-82m v1.0"
SR = 24000
MAX_TOKENS = 500

VOCAB = {c: i for i, c in enumerate(
    "$;:,.!?¡¿—…\"«»“” ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
    "ɑɐɒæɓʙβɔɕçɗɖðʤəɘɚɛɜɝɞɟʄɡɠɢʛɦɧħɥʜɨɪʝɭɬɫɮʟɱɯɰŋɳɲɴøɵɸθœɶʘɹɺɾɻʀʁɽʂʃʈʧʉʊʋⱱʌɣɤʍχʎʏʑʐʒʔʡʕʢǀǁǂǃˈˌːˑʼʴʰʱʲʷˠˤ˞↓↑→↗↘")}
VOCAB.update({"'": 176, "̩": 175, "ᵻ": 177})

# Amharic sound rules for romanised words, in misaki's American set.
_DIGRAPHS = [("sh", "ʃ"), ("ch", "ʧ"), ("zh", "ʒ"), ("ny", "nj"), ("gn", "nj"), ("ts", "ts"),
             ("ph", "p"), ("kh", "k"), ("th", "t"), ("dh", "d"), ("ai", "ɑj"), ("ay", "ɑj"), ("ie", "ijɛ"),
             ("ee", "i"), ("ou", "u"), ("oo", "u")]
_SINGLE = {"a": "ɑ", "e": "ɛ", "i": "i", "o": "O", "u": "u", "b": "b", "c": "k", "d": "d",
           "f": "f", "g": "ɡ", "h": "h", "j": "ʤ", "k": "k", "l": "l", "m": "m", "n": "n",
           "p": "p", "q": "k", "r": "ɹ", "s": "s", "t": "t", "v": "v", "w": "w", "x": "ʧ",
           "y": "j", "z": "z"}
_VOWELS = set("ɑɛiOu")


def amharic_phonemes(word: str) -> str | None:
    """A romanised Ethiopian word in misaki phonemes, stress on the first vowel. None if it has
    letters outside a to z."""
    w = word.lower()
    if not re.fullmatch(r"[a-z]+", w):
        return None
    w = re.sub(r"([bcdfghjklmnpqrstvwxyz])\1", r"\1", w)  # gemination is not heard in English
    out, i = [], 0
    while i < len(w):
        for a, b in _DIGRAPHS:
            if w.startswith(a, i):
                out.append(b)
                i += len(a)
                break
        else:
            out.append(_SINGLE[w[i]])
            i += 1
    ph = "".join(out)
    for k, ch in enumerate(ph):
        if ch in _VOWELS:
            return ph[:k] + "ˈ" + ph[k:]
    return ph


# Common Ethiopian names, places and words. Written by ear, misaki American phonemes.
ETHIOPIAN = {
    "Abebe": "ˈɑbɛbɛ", "Abeba": "ˈɑbɛbɑ", "Ababa": "ˈɑbɑbɑ", "Addis": "ˈɑdis",
    "Tigist": "ˈtiɡist", "Hawassa": "hɑwˈɑsɑ", "Awassa": "ɑwˈɑsɑ", "Mekelle": "mɛkˈɛlɛ",
    "Mekele": "mɛkˈɛlɛ", "Bahir": "bˈɑhiɹ", "Dar": "dˈɑɹ", "Tewodros": "tɛwˈOdɹOs",
    "Selam": "sɛlˈɑm", "Liya": "lˈijɑ", "Abel": "ˈɑbɛl", "Kaleb": "kˈɑlɛb", "Hohe": "hˈOhɛ",
    "injera": "inʤˈɛɹɑ", "Injera": "inʤˈɛɹɑ", "birr": "bˈɪɹ", "Birr": "bˈɪɹ",
    "Gondar": "ɡˈOndɑɹ", "Gonder": "ɡˈOndɛɹ", "Dire": "dˈiɹɛ", "Dawa": "dˈɑwɑ",
    "Adama": "ˈɑdɑmɑ", "Jimma": "ʤˈimɑ", "Harar": "hˈɑɹɑɹ", "Lalibela": "lɑlibˈɛlɑ",
    "Axum": "ˈɑksum", "Aksum": "ˈɑksum", "Dessie": "dˈɛsijɛ", "Debre": "dˈɛbɹɛ",
    "Markos": "mˈɑɹkOs", "Arba": "ˈɑɹbɑ", "Minch": "mˈinʧ", "Bishoftu": "biʃˈOftu",
    "Tigray": "tiɡɹˈɑj", "Amhara": "ɑmhˈɑɹɑ", "Oromia": "OɹˈOmijɑ", "Afar": "ˈɑfɑɹ",
    "Sidama": "sidˈɑmɑ", "Haile": "hˈɑjlɛ", "Selassie": "sɛlˈɑsijɛ", "Menelik": "mˈɛnɛlik",
    "Yohannes": "jOhˈɑnɛs", "Dawit": "dˈɑwit", "Meron": "mˈɛɹOn", "Hana": "hˈɑnɑ",
    "Bekele": "bɛkˈɛlɛ", "Kebede": "kɛbˈɛdɛ", "Alemu": "ˈɑlɛmu", "Girma": "ɡˈiɹmɑ",
    "Tesfaye": "tɛsfˈɑjɛ", "Mulugeta": "mulugˈɛtɑ", "Getachew": "ɡɛtˈɑʧɛw",
    "Haregewoin": "hɑɹɛɡˈɛwOjn", "Almaz": "ˈɑlmɑz", "Mesfin": "mˈɛsfin", "Solomon": "sˈɑləmən",
    "Yared": "jˈɑɹɛd", "Fikre": "fˈikɹɛ", "Bethlehem": "bˈɛtlɛhɛm", "Kidist": "kˈidist",
    "Mekdes": "mˈɛkdɛs", "Hirut": "hˈiɹut", "Tsion": "tsˈijOn", "Zewdu": "zˈɛwdu",
    "Ayele": "ˈɑjɛlɛ", "Wondimu": "wˈOndimu", "Negash": "nˈɛɡɑʃ", "Mengistu": "mɛnɡˈistu",
    "Meskel": "mˈɛskɛl", "Timket": "tˈimkɛt", "Enkutatash": "ɛnkutˈɑtɑʃ", "Genna": "ɡˈɛnɑ",
    "Fasika": "fˈɑsikɑ", "teff": "tˈɛf", "Teff": "tˈɛf", "shiro": "ʃˈiɹO", "Shiro": "ʃˈiɹO",
    "doro": "dˈOɹO", "wot": "wˈɑt", "wat": "wˈɑt", "kitfo": "kˈitfO", "tella": "tˈɛlɑ",
    "tej": "tˈɛʤ", "buna": "bˈunɑ", "Merkato": "mɛɹkˈɑtO", "Piassa": "pijˈɑsɑ", "Bole": "bˈOlɛ",
    "Kazanchis": "kɑzˈɑnʧis", "Megenagna": "mɛɡɛnˈɑnjɑ", "Ethio": "ˈitijO", "Telebirr": "tˈɛlɛbiɹ",
    "Amharic": "ɑmhˈæɹɪk", "Ge'ez": "ɡɛˈʔɛz", "Fidel": "fidˈɛl", "Tana": "tˈɑnɑ", "Abay": "ˈɑbɑj",
    "Awash": "ˈɑwɑʃ", "Semien": "sˈɛmijɛn", "Danakil": "dˈɑnɑkil", "Omo": "ˈOmO",
}

_g2p = None
_sess = None
_voices = None
_lock = threading.Lock()


def _fallback(token):
    """Words misaki does not know: romanised Amharic rules for names, espeak for the rest."""
    text = token.text
    if text[:1].isupper() or re.search(r"(?:[aeiou]{2}|[^aeiou]e$|sh|ch|ny|zh)", text.lower()):
        ph = amharic_phonemes(text)
        if ph:
            return ph, 2
    if _espeak is not None:
        return _espeak(token)
    return None, None


_espeak = None


def ready() -> bool:
    return _sess is not None


def load() -> bool:
    global _g2p, _sess, _voices, _espeak
    if not KOKORO_DIR:
        return False
    import onnxruntime as ort
    from misaki import en, espeak

    try:
        _espeak = espeak.EspeakFallback(british=False)
    except Exception:  # noqa: BLE001
        log.exception("espeak fallback unavailable; unknown English words are skipped")
    _g2p = en.G2P(trf=False, british=False, fallback=_fallback)
    for word, ph in ETHIOPIAN.items():
        _g2p.lexicon.golds[word] = ph
        _g2p.lexicon.golds.setdefault(word.lower(), ph)
    so = ort.SessionOptions()
    so.intra_op_num_threads = KOKORO_THREADS
    so.inter_op_num_threads = 1
    _sess = ort.InferenceSession(os.path.join(KOKORO_DIR, "kokoro-v1.0.onnx"), so,
                                 providers=["CPUExecutionProvider"])
    z = np.load(os.path.join(KOKORO_DIR, "voices-v1.0.bin"))
    _voices = {k: z[k] for k in z.files}
    speak("Hello, Abebe.")  # warm up
    return True


def phonemes(text: str) -> str:
    ps, _ = _g2p(text)
    return "".join(c for c in ps if c in VOCAB)


def _pieces(ps: str) -> list[str]:
    """Phoneme strings under the model's context, split at sentence and clause marks."""
    out, cur = [], ""
    for part in re.split(r"(?<=[.!?;:,—…])\s+", ps):
        if len(cur) + len(part) + 1 > MAX_TOKENS and cur:
            out.append(cur)
            cur = ""
        while len(part) > MAX_TOKENS:
            cut = part.rfind(" ", 0, MAX_TOKENS)
            cut = cut if cut > 0 else MAX_TOKENS
            out.append(part[:cut])
            part = part[cut:].lstrip()
        cur = f"{cur} {part}".strip()
    if cur:
        out.append(cur)
    return out


def speak(text: str, voice: str | None = None, speed: float = 1.0) -> np.ndarray:
    """English text -> float32 mono at 24 kHz."""
    if _sess is None:
        raise RuntimeError("kokoro not loaded")
    style_all = _voices.get(voice or KOKORO_VOICE) if _voices else None
    if style_all is None:
        style_all = _voices[KOKORO_VOICE]
    with _lock:
        ps = phonemes(text)
        audio = []
        for piece in _pieces(ps):
            ids = [VOCAB[c] for c in piece if c in VOCAB][:MAX_TOKENS]
            style = style_all[len(ids)]
            a = _sess.run(None, {"tokens": np.array([[0, *ids, 0]], dtype=np.int64),
                                 "style": style.astype(np.float32),
                                 "speed": np.array([speed], dtype=np.float32)})[0]
            audio.append(np.asarray(a, dtype=np.float32).reshape(-1))
            audio.append(np.zeros(int(SR * 0.12), dtype=np.float32))
    return np.concatenate(audio) if audio else np.zeros(0, dtype=np.float32)
