"""Exact lookups that go around the translation model.

The model translates proverbs word by word ("Congratulations on being hanged"
for a Meskel greeting). For a sentence that is exactly a known proverb or
greeting, the reviewed lexicon answer is better than any beam search, so it is
used instead.

Only whole sentences match, after a light normalisation (NFC, case, spaces,
end punctuation). Anything longer or different goes to the model as before.

Files (JSONL, from ml/datasets/lexicon/amh/hohe-translate-lexicons/):
  proverbs.jsonl   amharic, equivalent_en, meaning_en
  greetings.jsonl  en, am, addressee (m, f, pl, polite, any), occasion

Rules (decided 28 Nov 2026):
  - A proverb becomes its real English equivalent, or else its plain meaning.
  - English to Amharic uses the male form when the listener is unknown.
"""
from __future__ import annotations

import json
import os
import re
import unicodedata

#: Look in LEXICON_DIR, else <TRANSLATE_DIR>/lexicon.
LEXICON_DIR = os.environ.get("LEXICON_DIR", "").strip() or (
    os.path.join(os.environ.get("TRANSLATE_DIR", ""), "lexicon") if os.environ.get("TRANSLATE_DIR") else "")
LEXICON_ON = os.environ.get("LEXICON", "1") != "0"

_AM_EN: dict[str, tuple[str, str]] = {}   # key -> (english, kind)
_EN_AM: dict[str, tuple[str, str]] = {}   # key -> (amharic, kind)

_END = re.compile(r"[\s።፧፨!?.,;:፣፤፥፦\"'“”‘’«»]+$")
_START = re.compile(r"^[\s\"'“”‘’«»¡¿]+")
_WS = re.compile(r"[\s፡]+")
_PAREN = re.compile(r"\s*\([^)]*\)")
#: Listener order for English to Amharic: male first (the default), then forms
#: that do not depend on the listener, then the rest.
_ADDRESSEE_RANK = {"m": 0, "any": 1, "polite": 2, "pl": 3, "f": 4}


def key(text: str) -> str:
    t = unicodedata.normalize("NFC", text)
    t = _WS.sub(" ", t).strip()
    t = _START.sub("", _END.sub("", t))
    return t.lower()


def _clean_en(en: str) -> str:
    """'Good afternoon / hello (daytime)' -> 'Good afternoon'."""
    first = en.split(" / ")[0]
    out = _PAREN.sub("", first).strip()
    if "(" in en and not out:
        out = en
    # keep a closing ! or ? that the parenthesis cut off
    if out and out[-1] not in "!?." and en.rstrip().endswith(("!", "?")):
        out += en.rstrip()[-1]
    return out


def _en_keys(en: str) -> list[str]:
    keys = []
    for part in en.split(" / "):
        k = key(_PAREN.sub("", part))
        if k:
            keys.append(k)
    return keys


def _rows(path: str):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load(directory: str | None = None) -> int:
    """Read the lexicon files. Returns how many lookups are loaded."""
    _AM_EN.clear()
    _EN_AM.clear()
    d = directory or LEXICON_DIR
    if not LEXICON_ON or not d or not os.path.isdir(d):
        return 0
    for r in _rows(os.path.join(d, "proverbs.jsonl")):
        if r.get("accepted") is False:
            continue
        am = (r.get("amharic") or "").strip()
        en = (r.get("equivalent_en") or "").strip() or (r.get("meaning_en") or "").strip()
        if am and en:
            # "variants": other spellings of the same proverb (an older or regional wording)
            for form in [am, *(r.get("variants") or [])]:
                if form and form.strip():
                    _AM_EN.setdefault(key(form), (en, "proverb"))
            eq = (r.get("equivalent_en") or "").strip()
            # only a true English proverb maps back to an Amharic one, and not an
            # everyday phrase ("Life goes on") marked en_to_am false
            if eq and r.get("en_to_am") is not False:
                _EN_AM.setdefault(key(eq), (am, "proverb"))
    greet = [r for r in _rows(os.path.join(d, "greetings.jsonl"))
             if r.get("accepted") is not False and r.get("occasion") != "pronoun"]
    for r in greet:
        am, en = (r.get("am") or "").strip(), (r.get("en") or "").strip()
        if am and en and r.get("occasion") != "letter":
            _AM_EN.setdefault(key(am), (_clean_en(en), "greeting"))
    # Titles and letter phrases are ways to address someone ("Grandfather" is
    # said as "my father"), not translations of the English word.
    to_am = [r for r in greet if r.get("occasion") not in ("title", "letter")]
    ranked = sorted(to_am, key=lambda r: _ADDRESSEE_RANK.get(r.get("addressee"), 9))
    # The main English wording wins over an alternative after a slash, so
    # "Hello" is ሰላም and not "Good afternoon / hello".
    for pos in range(4):
        for r in ranked:
            am, en = (r.get("am") or "").strip(), (r.get("en") or "").strip()
            ks = _en_keys(en) if am and en else []
            if pos < len(ks):
                _EN_AM.setdefault(ks[pos], (am, "greeting"))
    return len(_AM_EN) + len(_EN_AM)


def lookup(sentence: str, direction: str) -> tuple[str, str] | None:
    """(translation, kind) when the whole sentence is a known proverb or greeting."""
    table = _AM_EN if direction == "am->en" else _EN_AM
    if not table:
        return None
    hit = table.get(key(sentence))
    if hit is None:
        return None
    return hit


def ready() -> bool:
    return bool(_AM_EN or _EN_AM)
