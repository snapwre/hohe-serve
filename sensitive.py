"""Does this text touch health, law or money? Then the answer should say "check with a person".

One job: sensitive(source, output) -> "health" | "legal" | "money" | None.
Both texts are scanned, because either side can carry the topic. Health wins
over legal, legal over money, since a wrong word costs most there.

English terms match as whole words with an optional plural or verb ending.
Amharic terms are stems: they may follow a one-letter or short prefix (በ, ለ,
የ, ከ, ስለ, ወደ ...) and may be followed by anything Ethiopic, because suffixes
fuse into the last letter (ሐኪም, ሐኪሙ, ሐኪሞች). Very short Amharic words are
written out as explicit patterns so they do not match inside unrelated words.
"""
from __future__ import annotations

import re

EN = {
    "health": """
        symptom symptoms medicine medication medicines drug dose dosage overdose tablet pill pills antibiotic
        injection vaccine vaccination pregnant pregnancy miscarriage contraception breastfeeding newborn baby
        infant toddler stool urine urination diarrhea diarrhoea vomit vomiting nausea blood bleeding pain
        ache fever cough rash swelling infection disease cancer diabetes malaria hiv tuberculosis asthma
        hospital clinic doctor nurse surgery surgeon ambulance emergency diagnosis allergy allergic
        headache chest breathing breathe dizzy fainting seizure wound burn fracture dialysis prescription
        pharmacy mental depression suicide
    """,
    "legal": """
        court lawyer attorney contract agreement lawsuit sue judge verdict sentence police arrest arrested
        detained detention prison jail crime criminal visa passport immigration asylum deportation permit
        residence citizenship custody divorce inheritance will testament witness evidence bail fine penalty
        law legal illegal license licence copyright patent notary affidavit tenant landlord lease eviction
        guardian warrant prosecutor
    """,
    "money": """
        bank loan credit debit mortgage interest transfer wire payment pay invoice tax taxes debt owe
        salary wage payroll deposit withdraw withdrawal account balance insurance investment invest
        shares stock currency exchange remittance fee refund fraud scam bitcoin crypto pension budget
        telebirr cbe transaction receipt
    """,
}

# Amharic stems, comma separated, phrases allowed. A trailing "$" means "this
# word, with only the usual endings" (for very short words).
AM = {
    "health": """
        ሐኪም, ሃኪም, ዶክተር, መድሃኒት, መድኃኒት, ሆስፒታል, ክሊኒክ, ጤና, ህመም, ሕመም, ታመመ, ታምሜ, ህክምና, ሕክምና, ክትባት,
        እርግዝና, ነፍሰ ጡር, ጨቅላ, ሕጻን, ህጻን, ሽንት, ሰገራ, ተቅማጥ, ትውከት, ማስታወክ, ማቅለሽለሽ, ትኩሳት, ሳል, ራስ ምታት,
        ሆድ ህመም, ሆድ ቁርጠት, ደም$, ደሙ, ደሜ, ቁስል, ስብራት, ነርስ, ቀዶ ጥገና, አምቡላንስ, ድንገተኛ አደጋ, ምርመራ,
        አለርጂ, ወባ, ኤችአይቪ, ካንሰር, ስኳር በሽታ, ደም ግፊት, ሳንባ, ማዞር, ራስ መሳት, ሕመምተኛ, ታካሚ, ፋርማሲ, መርፌ,
        ኪኒን, እንክብል, ወሊድ, ምጥ, ጡት ማጥባት, ድብርት, ራስን ማጥፋት, መተንፈስ, የደረት ህመም
    """,
    "legal": """
        ፍርድ ቤት, ጠበቃ, ውል, ፖሊስ, ወንጀል, ህግ$, ሕግ$, ህጋዊ, ሕጋዊ, ፍርድ, ዳኛ, ክስ, ተከሰሰ, እስር ቤት, እስረኛ, ታሰረ,
        ማስረጃ, ምስክር, ቪዛ, ፓስፖርት, ኢሚግሬሽን, ጥገኝነት, መኖሪያ ፈቃድ, ዜግነት, ፍቺ, ውርስ, ኑዛዜ, ዋስትና, ቅጣት,
        አከራይ, ተከራይ, ማስወጣት, አቃቤ ህግ, ሞግዚት, ኖተሪ, የመንጃ ፈቃድ
    """,
    "money": """
        ብድር, ባንክ, ገንዘብ, ማስተላለፍ, ወለድ, ደመወዝ, ክፍያ, ተከፈለ, ዕዳ, እዳ, ቀረጥ, ታክስ, የባንክ ሂሳብ, ቁጠባ, ኢንሹራንስ,
        ኢንቨስትመንት, አክሲዮን, ምንዛሪ, ሪሚታንስ, ማጭበርበር, ቴሌብር, ደረሰኝ, ጡረታ, በጀት, ብር$, ዶላር$, ዱቤ, ቼክ, ተቀማጭ ገንዘብ, ገንዘብ ማውጣት, ሂሳብ ቁጥር, ብድር ክፍያ, ወጪ, ኮሚሽን, የውጭ ምንዛሬ, ምንዛሬ, ማጭበርበሪያ, ሎተሪ, ሽያጭ ውል
    """,
}

_PREFIX = r"(?:ስለ|ወደ|ከ|በ|ለ|የ|እና|ና|ም|እ|ይ)?"
_ETH = "ሀ-፿"


def _en_regex(words: str) -> re.Pattern:
    alt = "|".join(re.escape(w) for w in sorted(set(words.split()), key=len, reverse=True))
    return re.compile(rf"\b(?:{alt})(?:s|es|ed|d|ing)?\b", re.I)


def _am_regex(cat: str) -> re.Pattern:
    parts = []
    for s in (x.strip() for x in AM[cat].replace("\n", " ").split(",")):
        if not s:
            continue
        if s.endswith("$"):
            parts.append(re.escape(s[:-1]) + "(?:ን|ና|ዬ|ዎ|ው|ሽ|ህ)?(?![" + _ETH + "])")
        else:
            parts.append(re.escape(s).replace("\\ ", "\\s+") + "[" + _ETH + "]*")
    return re.compile("(?<![" + _ETH + "])" + _PREFIX + "(?:" + "|".join(parts) + ")")


_EN = {c: _en_regex(w) for c, w in EN.items()}
_AM = {c: _am_regex(c) for c in AM}
ORDER = ("health", "legal", "money")

# Fixed greetings contain a topic word without being about it: ጤና ይስጥልኝ is
# "hello" and only literally "may health be given to me". They are removed
# before the check. Only the whole greeting is removed, so "ጤና" elsewhere in the
# text still counts.
_LETTER = "ሀ-ፚ"  # Ethiopic letters only, not the punctuation (፣ ። are inside _ETH)
_GREETING = re.compile(
    "(?<![" + _LETTER + "])ጤና\\s*ይስጥል(?:ኝ|ን|ሽ|ህ|ዎት|ዎ|ችሁ)?(?![" + _LETTER + "])"
)


def _strip_greetings(text: str) -> str:
    return _GREETING.sub(" ", text)


def sensitive(*texts: str) -> str | None:
    """Topic of the first matching category in ORDER across all given texts, else None."""
    joined = _strip_greetings("\n".join(t for t in texts if t))
    if not joined.strip():
        return None
    for cat in ORDER:
        if _EN[cat].search(joined) or _AM[cat].search(joined):
            return cat
    return None
