"""Romanized Amharic (Amharic typed in Latin letters) for Hohe Translate.

Two parts, both self-contained so serve.py only calls into them:

1. looks_romanized(text): is this Latin-script text Amharic ("endet neh",
   "sira tru new") rather than English? Each Latin word is English (in the
   word list from our English subtitle side), an Amharic cue (common romanized
   words: neh, nw, betam, selam, ngr), Amharic-shaped (endings such as -gn,
   -achu, -alehu, the clusters people type with dropped vowels), or neutral
   (words that are both: new, ye, be, ale, sew, gin, men). It is Amharic when the
   Amharic evidence is at least a third of the words and outweighs the English.

2. Converter: hohe-romanized, a ByT5-small fine-tune (roman -> Fidel) run by
   CTranslate2. Input is lower-cased, cut into pieces of at most ~110 bytes at
   spaces, converted as one batch, joined again. English words come back in
   Latin, emojis and digits as they were.

    TRANSLIT_DIR=/translit-model   CTranslate2 folder (config.json, model.bin)
    TRANSLIT_COMPUTE_TYPE=int8     float16 on a GPU
    TRANSLIT_BEAM=2

Also here, off by default: fold_homophones(), the Amharic homophone-letter fold
(ሐ/ኀ->ሀ, ሠ->ሰ, ዐ->አ, ፀ->ጸ with their orders) for the am->en source, behind
HOMOPHONE_FOLD=1. Not approved for production yet; it exists so it can be measured.
"""
from __future__ import annotations

import os
import re
import time
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
_LATIN_WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")
_ETHIOPIC = re.compile(r"[ሀ-፿ⶀ-⷟]")

# Romanized words that are not English, from real lines (bot logs, YouTube, Telegram).
CUES = set("""
endet indet endiet endat edet neh nesh nex negn negni nen nachu nachihu nachehu nachhu nachuu nw naw newu newe nwe
selam slm salam zare betam btam batam bettam dekmognal ene enie ante anchi tiru tru teru sira sra sera mn ngr nger
negr neger bcha bicha becha eski esti iski degmo dmo weys weym weyim weyme wst wust arif arife fkr fikir fiqir lij lj
alegn aleny algn yelem ylem ende endie enda yikirta yikrta ykrta eko iko abo wendime wendme wondime wendeme wandime
ehte ihte amesegnalehu ameseginalehu amesegnalew ameseginalw enamesegnalen egziabher yibarkh yebarkh tebarek
gobez konjo qonjo dehna ahun ahune bizu bzu tnsh tinish ngerugn negerugn eshi ishi exi awo aydelem adelem alawkm
alakm tilant tlant mnamn minamin sewoch sewochi swoch slk silk yemr yemir nurlin nurilin yimechih ymechh weyne
wayine koy qoy yilal ylal endezi endeza ezi eza ezih yihe yhe yihen yhen lemn lemin lmn lemndn mindnew mindinew
mndnew mndn sint snt yemiyawk yemitawk mitawk mtawku ebakachu ebakachihu ebakih ebakish amesegnalehu tolo gena
hulem hule hulum hulun mnm minim betach belay kezih keza kezaw tebarekelen yistilign ystlgn chigir chgr temari
fetena ayzoh ayzosh ere erre beka bekka nege lela lelit mata tewat seat sehat ferenj ahunm demo neber nbr
alebet alebign alebgn yasfelgal yichalal ychalal ayichalim aychalem echilalehu echlalew agegnalew agegnalehu
mifelg emifelg felge felgie felgalehu efelgalehu efelgalew alchlm alchilim tadiya tadia chaw yene yante yanchi
""".split())
# Both English and romanized Amharic: count for neither side.
NEUTRAL = set("""
new ye be ale sew kale ke bet nat lay gen men gin ly meta gar west set min man ko ka das lena ay shi lila yale sat
were e a m r b me to yet seat or ale da de le la ma mi na ne ta te wa we ya bale bete gize tena ena ina and
hi hey wow
""".split()) - {"or", "and", "hi", "hey", "wow", "to", "me", "were", "a"}
_SHAPE = re.compile(
    r"(?:gn|ny)(?:e|i)?$|achu$|achihu$|achehu$|alehu$|alew$|alen$|ochu?$|och$|ognal$|egnal$|ilign$|ulign$"
    r"|^(?:yemi|yemt|eyet|eya|alt|ayt|ays|lem|yet|mit|mt|sit|st)[a-z]{3,}"
    r"|[^aeiou\s]{2}(?:gn|ch|sh)|^[bkly][a-z]*(?:och|achn|achin)$")


def _load_english() -> set[str]:
    p = Path(os.environ.get("ROMANIZED_EN_WORDS", HERE / "romanized_en.txt"))
    try:
        words = p.read_text().split()
    except OSError:
        words = []
    return set(words[:20000]) - CUES


_EN = _load_english()


def classify(text: str) -> dict:
    """Counts behind the decision, for debugging and for the response."""
    t = unicodedata.normalize("NFC", text).lower()
    words = _LATIN_WORD.findall(t)
    am = en = neutral = 0.0
    for w in words:
        if w in CUES:
            am += 1
        elif w in NEUTRAL:
            neutral += 1
        elif w in _EN:
            en += 1
        elif _SHAPE.search(w):
            am += 0.8
        elif len(w) >= 3:
            # an unknown word: not in the English list, so more likely Amharic
            am += 0.6
        else:
            am += 0.2
    n = len(words)
    return {"words": n, "amharic": round(am, 2), "english": en, "neutral": neutral,
            "ethiopic": bool(_ETHIOPIC.search(t))}


def looks_romanized(text: str) -> bool:
    c = classify(text)
    if c["ethiopic"] or c["words"] == 0:
        return False
    n, am, en = c["words"], c["amharic"], c["english"]
    if am < 0.9:
        return False
    # code-mixed lines count: the converter leaves the English words in Latin
    return am >= 0.3 * n and am >= 0.5 * en


# ---------------------------------------------------------------- homophones
_FOLD = {}
for _a, _b in ((0x1210, 0x1200), (0x1280, 0x1200), (0x1220, 0x1230), (0x12D0, 0x12A0), (0x1340, 0x1338)):
    for _i in range(8):
        _FOLD[chr(_a + _i)] = chr(_b + _i)
HOMOPHONE_FOLD = os.environ.get("HOMOPHONE_FOLD", "0") == "1"


def fold_homophones(text: str) -> str:
    """ሐ/ኀ->ሀ, ሠ->ሰ, ዐ->አ, ፀ->ጸ, each with its vowel orders. Off unless asked for."""
    return "".join(_FOLD.get(c, c) for c in text)


# ---------------------------------------------------------------- converter
TRANSLIT_DIR = os.environ.get("TRANSLIT_DIR", "").strip()
TRANSLIT_DEVICE = os.environ.get("TRANSLIT_DEVICE", "cpu").strip() or "cpu"
TRANSLIT_COMPUTE_TYPE = os.environ.get("TRANSLIT_COMPUTE_TYPE", "float16" if TRANSLIT_DEVICE == "cuda" else "int8")
TRANSLIT_THREADS = max(1, int(os.environ.get("TRANSLIT_THREADS", str(max(1, (os.cpu_count() or 1) // 2)))))
TRANSLIT_BEAM = max(1, int(os.environ.get("TRANSLIT_BEAM", "2")))
TRANSLIT_MODEL_NAME = os.environ.get("TRANSLIT_MODEL_NAME", "hohe-romanized v0.1")
_PIECE_BYTES = 110
_translator = None


def load() -> bool:
    """Load the CTranslate2 model if TRANSLIT_DIR is set. Returns whether it is ready."""
    global _translator
    if not TRANSLIT_DIR or not os.path.isdir(TRANSLIT_DIR):
        return False
    import ctranslate2
    kw = {"inter_threads": 1}
    if TRANSLIT_DEVICE == "cpu":
        kw["intra_threads"] = TRANSLIT_THREADS
    _translator = ctranslate2.Translator(TRANSLIT_DIR, device=TRANSLIT_DEVICE,
                                         compute_type=TRANSLIT_COMPUTE_TYPE, **kw)
    return True


def ready() -> bool:
    return _translator is not None


def _tokens(s: str) -> list[str]:
    # ByT5: one token per UTF-8 byte; the CTranslate2 vocabulary names byte b as chr(b).
    return [chr(b) for b in s.encode("utf-8")] + ["</s>"]


def _text(tokens: list[str]) -> str:
    bs = bytearray()
    for t in tokens:
        if len(t) == 1 and ord(t) < 256:
            bs.append(ord(t))
    return bs.decode("utf-8", errors="ignore")


def _pieces(line: str) -> list[str]:
    out, buf = [], ""
    for w in line.split(" "):
        cand = (buf + " " + w) if buf else w
        if buf and len(cand.encode()) > _PIECE_BYTES:
            out.append(buf)
            buf = w
        else:
            buf = cand
    if buf:
        out.append(buf)
    return out


def to_fidel(text: str) -> tuple[str, int]:
    """Romanized Amharic -> Fidel. Returns (fidel, compute_ms). Needs load()."""
    if _translator is None:
        raise RuntimeError("romanized converter is not loaded")
    t0 = time.monotonic()
    lines = [re.sub(r"[ \t]+", " ", ln).strip().lower()
             for ln in unicodedata.normalize("NFC", text).split("\n")]
    plan, batch = [], []
    for ln in lines:
        ps = _pieces(ln) if ln else []
        plan.append(len(ps))
        batch += ps
    outs = []
    if batch:
        res = _translator.translate_batch([_tokens(p) for p in batch], beam_size=TRANSLIT_BEAM,
                                          max_decoding_length=min(1024, 4 * max(len(p.encode()) for p in batch) + 16),
                                          max_batch_size=32)
        outs = [_text(r.hypotheses[0]) for r in res]
    it = iter(outs)
    joined = "\n".join(" ".join(next(it) for _ in range(k)) for k in plan)
    return joined.strip(), int((time.monotonic() - t0) * 1000)
