import re

DIACRITICS_RE = re.compile(r"[\u0617-\u061A\u064B-\u0652]")
URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
MENTION_RE = re.compile(r"@\w+")
WHITESPACE_RE = re.compile(r"\s+")
ALEF_RE = re.compile(r"[إأآ]")
TATWEEL = "\u0640"

LEVELS = ("raw", "light", "full")


def clean_text(text, level="full"):
    """Clean Arabic text at one of three levels: raw, light or full.

    raw   : only collapses whitespace.
    light : removes URLs, mentions, diacritics and tatweel.
    full  : light plus alef, ya and ta marbuta normalization.
    """
    if level not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}")

    text = WHITESPACE_RE.sub(" ", str(text)).strip()
    if level == "raw":
        return text

    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = DIACRITICS_RE.sub("", text)
    text = text.replace(TATWEEL, "")

    if level == "full":
        text = ALEF_RE.sub("ا", text)
        text = text.replace("ى", "ي").replace("ة", "ه")

    return WHITESPACE_RE.sub(" ", text).strip()