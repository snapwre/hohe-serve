"""Pre and post steps around Hohe Translate. No model, no heavy imports.

Three jobs, all conservative: when unsure, leave the text exactly as it was.

1. Instruction phrases. People type "<text> to english" or "translate: <text>".
   The phrase is not part of the message, and the model reads it as text
   (it once turned an Amharic proverb plus "to english" into a looping
   bathroom sentence). Strip it, and use it as a direction hint.
2. Repetition. Beam search can still loop. Collapse a phrase repeated three or
   more times in a row (a word four or more times).
3. Dates and clock times. The model translates "Meskerem 1" literally, but an
   Ethiopian date is not the same date as its Gregorian twin, and an Ethiopian
   "2 o'clock" is 8 AM. When the source holds an explicit full date or a clock
   time with a period word, append the converted form in parentheses.

Times: the spoken Amharic hour is the Western hour minus six, and the period
word (ጠዋት, ቀን/ከሰዓት, ማታ, ሌሊት) is what makes it unambiguous. Each period
word covers exactly one run of six hours, so an hour that does not fit its
period word is left alone rather than guessed at.
"""
from __future__ import annotations

import re
from datetime import date

# ------------------------------------------------------------------ instructions

_ETH = r"[ሀ-᎟ⶀ-⷟]"
_LANG_EN = r"(?:english|ingilizi|inglizegna)"
_LANG_AM = r"(?:amharic|amarigna|amharigna)"
_TAIL_EN = re.compile(
    rf"[\s,;:\-–—]*\b(?:(?:to|into|in)\s+({_LANG_EN}|{_LANG_AM}))\s*[.!?]*\s*$", re.I)
_HEAD_STRICT = re.compile(
    rf"^\s*(?:please\s+)?translate(?:\s+(?:this|it|the\s+following|following))?"
    rf"(?:\s+(?:to|into|in)\s+({_LANG_EN}|{_LANG_AM}))?\s*[:\-–—]\s*", re.I)
_HEAD_THIS = re.compile(
    rf"^\s*(?:please\s+)?translate\s+(?:this|it|the\s+following)"
    rf"(?:\s+(?:to|into|in)\s+({_LANG_EN}|{_LANG_AM}))?\s*[:\-–—]?\s*", re.I)
_AM_LANG = r"(እንግሊዝኛ|አማርኛ|እንግሊዘኛ)"
_AM_VERB = r"(?:\s*(?:ተርጉም(?:ልኝ|ልን|ልኝ)?|አስተርጉም(?:ልኝ)?|ቀይር(?:ልኝ)?|ተረጎምልኝ))?"
_TAIL_AM = re.compile(rf"[\s,;:፣፤።\-–—]*(?:ወደ|በ)\s*{_AM_LANG}{_AM_VERB}\s*[.።!]*\s*$")
_HEAD_AM = re.compile(rf"^\s*(?:(?:ወደ|በ)\s*{_AM_LANG})?\s*(?:ተርጉም(?:ልኝ|ልን)?|አስተርጉም(?:ልኝ)?)\s*[:፡\-–—]?\s*")
_HEAD_AM_LANG = re.compile(rf"^\s*(?:ወደ|በ)\s*{_AM_LANG}\s*[:፡\-–—]\s*")


def _target(word: str) -> str:
    w = word.lower()
    return "am->en" if w in ("english", "ingilizi", "inglizegna", "እንግሊዝኛ", "እንግሊዘኛ") else "en->am"


def _script_ok(text: str, direction: str) -> bool:
    """A hint is only believed when the rest of the message is in the other language."""
    eth = sum(1 for c in text if re.match(_ETH, c))
    latin = sum(1 for c in text if c.isascii() and c.isalpha())
    if direction == "am->en":
        return eth > 0 and eth >= latin
    return latin > 0 and latin > eth


def strip_instruction(text: str) -> tuple[str, str | None]:
    """Returns (clean text, direction hint or None). Unchanged text when unsure."""
    t = text.strip()
    hint = None
    for _ in range(2):  # a head and a tail can both be present
        before = t
        for rx in (_HEAD_STRICT, _HEAD_THIS, _HEAD_AM, _HEAD_AM_LANG):
            m = rx.match(t)
            if m and t[m.end():].strip():
                lang = next((g for g in m.groups() if g), None)
                rest = t[m.end():].strip()
                if lang is None or _script_ok(rest, _target(lang)):
                    t = rest
                    hint = _target(lang) if lang else hint
                    break
        for rx in (_TAIL_EN, _TAIL_AM):
            m = rx.search(t)
            if m and t[:m.start()].strip():
                rest = t[:m.start()].strip()
                d = _target(m.group(1))
                if _script_ok(rest, d):
                    t, hint = rest, d
                    break
        if t == before:
            break
    # Leave a trailing sentence mark that the phrase hid ("hello, to english")
    return (t, hint) if t != text.strip() else (text.strip(), None)


# ------------------------------------------------------------------- repetition

_PUNCT = re.compile(r"[^\wሀ-᎟]+", re.U)


def _key(w: str) -> str:
    return _PUNCT.sub("", w).lower()


def collapse_repeats(text: str) -> str:
    """Keep one copy of a phrase repeated 3+ times in a row (a single word, 4+)."""
    words = text.split()
    if len(words) < 3:
        return text
    keys = [_key(w) for w in words]
    out: list[str] = []
    i, n = 0, len(words)
    while i < n:
        hit = False
        for size in range(1, min(12, (n - i) // 2) + 1):
            need = 4 if size == 1 else 3
            reps = 1
            while i + (reps + 1) * size <= n and keys[i:i + size] == keys[i + reps * size:i + (reps + 1) * size] \
                    and any(keys[i:i + size]):
                reps += 1
            if reps >= need:
                out.extend(words[i:i + size])
                i += reps * size
                hit = True
                break
        if not hit:
            out.append(words[i])
            i += 1
    res = " ".join(out).rstrip(",;፣፤ ")
    # The last copy carried the real ending; keep whatever mark the original ended on.
    if res != " ".join(words) and text.rstrip()[-1:] in ".።!?፧" and res[-1:] not in ".።!?፧":
        res += text.rstrip()[-1]
    return res


# ---------------------------------------------------------------------- calendar

#: Ethiopian 1 Meskerem 2019 is Gregorian 11 September 2026. Everything below is
#: counted in days from Ethiopian 1/1/1, with a leap day at the end of every
#: year that leaves remainder 3 when divided by 4 (Pagume then has six days).
_ETHIOPIC_EPOCH_JDN = 1724221
#: Python's date ordinal 1 (0001-01-01 Gregorian) is Julian Day Number 1721426.
_JDN_OFFSET = 1721425

ETH_MONTHS = ["መስከረም", "ጥቅምት", "ኅዳር", "ታኅሣሥ", "ጥር", "የካቲት", "መጋቢት",
              "ሚያዝያ", "ግንቦት", "ሰኔ", "ሐምሌ", "ነሐሴ", "ጳጉሜ"]
#: Every spelling people use, mapped to the month number.
_ETH_SPELL = {
    "መስከረም": 1, "ጥቅምት": 2, "ኅዳር": 3, "ህዳር": 3, "ኀዳር": 3, "ታኅሣሥ": 4, "ታህሳስ": 4, "ታኅሳስ": 4,
    "ጥር": 5, "ጠር": 5, "የካቲት": 6, "መጋቢት": 7, "ሚያዝያ": 8, "ሚያዚያ": 8, "ግንቦት": 9, "ሰኔ": 10,
    "ሐምሌ": 11, "ሃምሌ": 11, "ሀምሌ": 11, "ነሐሴ": 12, "ነሃሴ": 12, "ጳጉሜ": 13, "ጳጉሜን": 13, "ጷጉሜ": 13,
}
_ETH_RX = "|".join(sorted(_ETH_SPELL, key=len, reverse=True))
EN_MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
             "September", "October", "November", "December"]
_EN_SPELL = {m.lower(): i + 1 for i, m in enumerate(EN_MONTHS)}
_EN_SPELL.update({"jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7, "aug": 8, "sep": 9,
                  "sept": 9, "oct": 10, "nov": 11, "dec": 12})
_EN_RX = "|".join(sorted(_EN_SPELL, key=len, reverse=True))


def eth_leap(y: int) -> bool:
    return y % 4 == 3


def eth_jdn(y: int, m: int, d: int) -> int:
    return _ETHIOPIC_EPOCH_JDN + 365 * (y - 1) + y // 4 + 30 * (m - 1) + d - 1


def eth_valid(y: int, m: int, d: int) -> bool:
    if not (1 <= m <= 13 and d >= 1 and y >= 1):
        return False
    return d <= (30 if m <= 12 else (6 if eth_leap(y) else 5))


def eth_to_greg(y: int, m: int, d: int) -> date:
    return date.fromordinal(eth_jdn(y, m, d) - _JDN_OFFSET)


def greg_to_eth(g: date) -> tuple[int, int, int]:
    jdn = g.toordinal() + _JDN_OFFSET
    n = jdn - _ETHIOPIC_EPOCH_JDN
    y = n // 366 + 1
    while eth_jdn(y + 1, 1, 1) <= jdn:
        y += 1
    doy = jdn - eth_jdn(y, 1, 1)
    return y, doy // 30 + 1, doy % 30 + 1


_GEEZ = {c: v for c, v in zip("፩፪፫፬፭፮፯፰፱", range(1, 10))}
_GEEZ.update({c: v for c, v in zip("፲፳፴፵፶፷፸፹፺", range(10, 100, 10))})


def geez_to_int(s: str) -> int | None:
    """፩..፺, ፻ (hundred) as in ፳፻፲፱ = 2019. None for anything else (including ፼)."""
    total = cur = 0
    for ch in s:
        if ch in _GEEZ:
            cur += _GEEZ[ch]
        elif ch == "፻":
            total += (cur or 1) * 100
            cur = 0
        else:
            return None
    return (total + cur) or None


def _num(s: str) -> int | None:
    return int(s) if s.isascii() and s.isdigit() else geez_to_int(s)


_ETH_DATE = re.compile(
    rf"(?<!\d)(?:(?P<d1>\d{{1,2}}|[፩-፺]{{1,3}})\s*(?:ቀን\s*)?(?P<m1>{_ETH_RX})|(?P<m2>{_ETH_RX})\s*(?P<d2>\d{{1,2}}|[፩-፺]{{1,3}})(?:\s*ቀን)?)"
    rf"\s*[,፣/\-]?\s*(?:የ)?(?P<y>\d{{4}}|[፩-፺፻]{{2,8}})(?!\d)(?P<mark>\s*ዓ[./]?\s*ም\.?)?")
_EN_DATE = re.compile(
    rf"\b(?:(?P<m1>{_EN_RX})\.?\s+(?P<d1>\d{{1,2}})(?:st|nd|rd|th)?"
    rf"|(?P<d2>\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?(?P<m2>{_EN_RX})\.?)"
    rf"\s*,?\s*(?P<y>\d{{4}})(?!\d)", re.I)


def eth_dates_to_greg(text: str) -> list[str]:
    out = []
    for m in _ETH_DATE.finditer(text):
        d = _num(m["d1"] or m["d2"])
        mo = _ETH_SPELL[m["m1"] or m["m2"]]
        y = _num(m["y"])
        if not d or not y:
            continue
        # A year past 2025 beside an Ethiopian month is more likely a typo or a
        # Gregorian year than a real Ethiopian one; say nothing.
        if not (1900 <= y <= (2030 if m["mark"] else 2025)) or not eth_valid(y, mo, d):
            continue
        g = eth_to_greg(y, mo, d)
        s = f"{EN_MONTHS[g.month - 1]} {g.day}, {g.year}"
        if s not in out:
            out.append(s)
    return out


def greg_dates_to_eth(text: str) -> list[str]:
    out = []
    for m in _EN_DATE.finditer(text):
        d = int(m["d1"] or m["d2"])
        mo = _EN_SPELL[(m["m1"] or m["m2"]).lower()]
        y = int(m["y"])
        if not (1900 <= y <= 2100):
            continue
        try:
            g = date(y, mo, d)
        except ValueError:
            continue
        ey, em, ed = greg_to_eth(g)
        s = f"{ETH_MONTHS[em - 1]} {ed} ቀን {ey} ዓ.ም."
        if s not in out:
            out.append(s)
    return out


# ------------------------------------------------------------------------- clock

#: period word -> (period, Ethiopian hours it can be paired with). Each word
#: covers one run of six Western hours, so an hour that does not fit is left
#: alone rather than guessed at.
_PERIODS = {
    "ጠዋት": ("morning", {12, 1, 2, 3, 4, 5}),
    "ጧት": ("morning", {12, 1, 2, 3, 4, 5}),
    "ንጋት": ("morning", {12, 1, 2, 3, 4, 5}),
    "ከሰዓት": ("day", {6, 7, 8, 9, 10, 11}),
    "ቀን": ("day", {6, 7, 8, 9, 10, 11}),
    "ማታ": ("evening", {12, 1, 2, 3, 4, 5}),
    "ምሽት": ("evening", {12, 1, 2, 3, 4, 5}),
    "ሌሊት": ("night", {12, 6, 7, 8, 9, 10, 11}),
}
for _w, _src in (("ጠዋቱ", "ጠዋት"), ("ምሽቱ", "ምሽት"), ("ሌሊቱ", "ሌሊት"), ("ጧቱ", "ጧት")):
    _PERIODS[_w] = _PERIODS[_src]
_P_RX = "|".join(sorted(_PERIODS, key=len, reverse=True))
# Optional ከ prefix and ቱ/ኑ suffix cover ከጠዋቱ, ከቀኑ, ከምሽቱ, ከሌሊቱ.
_PW = rf"(?:ከ)?(?:{_P_RX})(?:ቱ|ኑ)?"
#: Minute words after the hour: half, quarter, quarter-to, N minutes to, N minutes past.
_Q = r"(?:\s*(?:ተኩል|ሩብ\s*ጉዳይ|ሩብ|\d{1,2}\s*ደቂቃ\s*ጉዳይ|ከ\s*\d{1,2}\s*ደቂቃ))?"
_AM_TIME = re.compile(
    rf"(?<![\d:])(?:"
    rf"(?P<pa>{_PW})\s*(?:ሰዓት\s*)?(?P<ha>\d{{1,2}})(?::(?P<na>[0-5]\d))?(?:\s*ሰዓት)?(?P<qa>{_Q})"
    rf"|(?P<pre>በ)?\s*(?P<hb>\d{{1,2}})(?::(?P<nb>[0-5]\d))?\s*ሰዓት(?P<qb>{_Q})(?:\s*(?P<pb>{_PW}))?"
    rf"|ሰዓት\s*(?P<hc>\d{{1,2}})(?::(?P<nc>[0-5]\d))?(?P<qc>{_Q})"
    rf")(?![\d:])")
_EN_TIME = re.compile(
    r"(?<![\d:.])(?P<h>\d{1,2})(?::(?P<n>[0-5]\d))?\s*(?P<ap>[ap])\.?\s?m\b\.?", re.I)
_EN_TIME24 = re.compile(r"(?<![\d:.])(?P<h>1[3-9]|2[0-3]):(?P<n>[0-5]\d)(?![\d:])")


def _period_of(word: str) -> tuple[str, set[int]]:
    for w in (word, word[1:] if word.startswith("ከ") else word,
              word[:-1] if word[-1:] in "ቱኑ" else word,
              (word[1:] if word.startswith("ከ") else word)[:-1]):
        if w in _PERIODS:
            return _PERIODS[w]
    raise KeyError(word)


def _h24_from_eth(period: str, e: int) -> int:
    if period == "morning":
        return 6 if e == 12 else e + 6
    if period == "day":
        return e + 6
    if period == "evening":
        return 18 if e == 12 else e + 18
    return 6 if e == 12 else e - 6  # night, 6..11 -> 0..5, 12 -> dawn


def _qualifier(q: str) -> int | None:
    """Minutes added by a minute word; negative for 'to'. None when there is none."""
    q = q.strip()
    if not q:
        return None
    if q == "ተኩል":
        return 30
    if q == "ሩብ":
        return 15
    if q.startswith("ሩብ"):
        return -15
    n = int(re.search(r"\d+", q).group())
    return -n if q.endswith("ጉዳይ") else n


def _fmt(total: int) -> str:
    total %= 1440
    h, mi = divmod(total, 60)
    return f"{h % 12 or 12}:{mi:02d} {'AM' if h < 12 else 'PM'}"


def _eth_times(text: str):
    """(Ethiopian hour, minutes, [Western clock strings]) for each believable time."""
    for m in _AM_TIME.finditer(text):
        g = m.groupdict()
        e = int(g["ha"] or g["hb"] or g["hc"])
        mins = int(g["na"] or g["nb"] or g["nc"] or 0)
        word = g["pa"] or g["pb"]
        q = _qualifier(g["qa"] or g["qb"] or g["qc"] or "")
        if not 1 <= e <= 12:
            continue
        if q is not None:
            if mins:
                continue
            delta = q
        else:
            delta = 0
        if word:
            period, ok = _period_of(word)
            if e not in ok:
                continue
            starts = [_h24_from_eth(period, e) * 60]
        else:
            # No period word: only believed as a clock time with a clear cue,
            # "በ3 ሰዓት", "ሰዓት 3", or a minute word. Then both halves of the day fit.
            if not (g["pre"] or g["hc"] or q is not None or g["nb"]):
                continue
            base = ((e + 6) % 12) * 60
            starts = [base, base + 720]
        yield e, mins + delta, [_fmt(s + mins + delta) for s in starts]


def eth_times_to_west(text: str) -> list[str]:
    out = []
    for _e, _m, res in _eth_times(text):
        s = " or ".join(res)
        if s not in out:
            out.append(s)
    return out


def _eth_clock(h24: int, mins: int) -> str:
    if 6 <= h24 < 12:
        word, e = "ጠዋት", h24 - 6 or 12
    elif h24 == 12:
        word, e = "ቀን", 6
    elif 12 < h24 < 18:
        word, e = "ከሰዓት", h24 - 6
    elif 18 <= h24 < 24:
        word, e = "ማታ", h24 - 18 or 12
    else:
        word, e = "ሌሊት", h24 + 6
    if mins == 0:
        tail = f"{e} ሰዓት"
    elif mins == 30:
        tail = f"{e} ሰዓት ተኩል"
    elif mins == 15:
        tail = f"{e} ሰዓት ሩብ"
    elif mins == 45:
        e2 = e % 12 + 1
        return f"{word} {e2} ሰዓት ሩብ ጉዳይ" if e != 11 and e != 12 else f"{word} {e}:45 ሰዓት"
    else:
        tail = f"{e}:{mins:02d} ሰዓት"
    return f"{word} {tail}"


def west_times_to_eth(text: str) -> list[str]:
    out = []

    def add(h24: int, mins: int) -> None:
        s = _eth_clock(h24, mins)
        if s not in out:
            out.append(s)

    for m in _EN_TIME.finditer(text):
        h, mins = int(m["h"]), int(m["n"] or 0)
        if not 1 <= h <= 12:
            continue
        pm = m["ap"].lower() == "p"
        add((h % 12) + (12 if pm else 0), mins)
    for m in _EN_TIME24.finditer(text):
        add(int(m["h"]), int(m["n"]))
    return out


# -------------------------------------------------------------------- annotation

_END = re.compile(r"([.።!?፧\"'»”)\s]*)$")


ETH_LATIN = ["Meskerem", "Tikimt", "Hidar", "Tahsas", "Tir", "Yekatit", "Megabit", "Miyazya",
             "Ginbot", "Sene", "Hamle", "Nehase", "Pagume"]
_ETH_LATIN_RX = (r"meskerem|meskarem|tikimt|tikemt|tekemt|hidar|hedar|tahsas|tahisas|tir|ter|"
                 r"yekatit|megabit|miyazya|miyazia|ginbot|genbot|sene|hamle|nehase|nehasse|pagumen|pagume")
_ANY_MONTH = f"{_EN_RX}|{_ETH_LATIN_RX}"


def fix_literal(source: str, translation: str) -> str:
    """Amharic to English: the model copies an Ethiopian date or hour as if it
    were Western ("መስከረም 17 2019" -> "September 17, 2019", "ማታ 2 ሰዓት" ->
    "2 p.m"). Where that literal copy is found, put the converted value in its
    place, so the sentence does not say two different things."""
    for m in _ETH_DATE.finditer(source):
        d, y = _num(m["d1"] or m["d2"]), _num(m["y"])
        mo = _ETH_SPELL[m["m1"] or m["m2"]]
        if not d or not y or not (1900 <= y <= (2030 if m["mark"] else 2025)) or not eth_valid(y, mo, d):
            continue
        g = eth_to_greg(y, mo, d)
        greg = f"{EN_MONTHS[g.month - 1]} {g.day}, {g.year}"
        lit = re.compile(rf"\b(?:(?:{_ANY_MONTH})\.?\s+{d}(?:st|nd|rd|th)?|{d}(?:st|nd|rd|th)?\s+(?:of\s+)?(?:{_ANY_MONTH})\.?)"
                         rf"\s*,?\s*{y}(?:\s*(?:E\.?C\.?|A\.?D\.?))?(?!\d)", re.I)
        translation = lit.sub(f"{greg} ({ETH_LATIN[mo - 1]} {d}, {y} E.C.)", translation, count=1)
    for e, mins, res in _eth_times(source):
        if len(res) != 1:
            continue
        mm = rf"(?::{mins:02d})" + ("" if mins else "?")
        lit = re.compile(rf"(?<![\d:]){e}{mm}\s*(?:a\.?\s?m\b(?:\.(?=\s*\w))?|p\.?\s?m\b(?:\.(?=\s*\w))?|o'?\s?clock\b)", re.I)
        translation = lit.sub(res[0], translation, count=1)
    return translation


def annotate(source: str, translation: str, direction: str) -> tuple[str, list[str]]:
    """Append converted dates and clock times, in parentheses, to one sentence."""
    if not translation.strip():
        return translation, []
    if direction == "am->en":
        translation = fix_literal(source, translation)
    extra = (eth_dates_to_greg(source) + eth_times_to_west(source)) if direction == "am->en" \
        else (greg_dates_to_eth(source) + west_times_to_eth(source))
    low = translation.lower()
    extra = [e for e in extra if e.lower() not in low and e.lower().replace(":00", "") not in low]
    if not extra:
        return translation, []
    m = _END.search(translation)
    body, tail = translation[:m.start()], m.group(1)
    return f"{body} ({'; '.join(extra)}){tail}", extra
