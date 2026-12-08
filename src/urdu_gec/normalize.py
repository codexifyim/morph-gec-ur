"""Deterministic Urdu text normalisation + tokenisation.

Applied IDENTICALLY to source and target so that orthographic noise never
becomes a fake 'grammar edit'. Every choice is a flag so the paper can state
exactly what was done.
"""
from __future__ import annotations
import re
import unicodedata

_CHAR_MAP = {
    "\u064a": "\u06cc",  # Arabic yeh  -> Farsi/Urdu yeh
    "\u0649": "\u06cc",  # alef maksura -> Urdu yeh
    "\u0643": "\u06a9",  # Arabic kaf  -> Urdu kaf
    "\u0647": "\u06c1",  # Arabic heh  -> heh goal
    "\u0640": "",        # tatweel
    "\u200d": "",        # ZWJ
    "\u200f": "", "\u200e": "", "\ufeff": "", "\u00a0": " ",
}
_DIAC = re.compile("[\u064b-\u065f\u0670\u06d6-\u06ed]")
_ARABIC_INDIC = {ord(c): ord("0") + i for i, c in enumerate("\u0660\u0661\u0662\u0663\u0664\u0665\u0666\u0667\u0668\u0669")}
_EXT_INDIC = {ord(c): ord("0") + i for i, c in enumerate("\u06f0\u06f1\u06f2\u06f3\u06f4\u06f5\u06f6\u06f7\u06f8\u06f9")}
_PUNCT_MAP = {"\u060c": "\u060c", ",": "\u060c", "\u061b": "\u061b", "\u061f": "\u061f", "?": "\u061f"}


def normalize(text: str, *, strip_diacritics: bool = True, digits: str = "ascii",
              zwnj: str = "keep", unify_punct: bool = False) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = "".join(_CHAR_MAP.get(c, c) for c in text)
    if strip_diacritics:
        text = _DIAC.sub("", text)
    if digits == "ascii":
        text = text.translate(_ARABIC_INDIC).translate(_EXT_INDIC)
    if zwnj == "remove":
        text = text.replace("\u200c", "")
    if unify_punct:
        text = "".join(_PUNCT_MAP.get(c, c) for c in text)
    return re.sub(r"\s+", " ", text).strip()


_WORD = (r"[\w\u200c\u064b-\u065f\u0670\u06d6-\u06ed]+"
         r"(?:[.,\u066b\u066c][0-9\u06f0-\u06f9]+)*")
_TOKEN_RE = re.compile(_WORD + r"|[^\w\s]", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Rule-based tokenizer: words (incl. ZWNJ) stay whole, every punctuation
    mark (including the Urdu full stop U+06D4) is its own token."""
    return _TOKEN_RE.findall(text)
