"""Amharic text normalization.

Amharic (Ge'ez script) has several characters that sound the same but are written
differently (e.g. ሀ/ሐ/ኀ, ሰ/ሠ, አ/ዐ, ጸ/ፀ). Mapping them to one form reduces
vocabulary sparsity, which helps classical and neural models alike.
"""
import re

# (variant row start, canonical row start); each row has 7 vowel orders
_ROWS = [
    ("ሐ", "ሀ"), ("ኀ", "ሀ"),
    ("ሠ", "ሰ"),
    ("ዐ", "አ"),
    ("ፀ", "ጸ"),
]

_MAP = {}
for variant, canonical in _ROWS:
    for i in range(7):
        _MAP[chr(ord(variant) + i)] = chr(ord(canonical) + i)
# common single-character variants
_MAP.update({"ሃ": "ሀ", "ኣ": "አ", "ዓ": "አ"})

_PUNCT = re.compile(r"[።፣፤፥፦፧፨!?.,;:\"'()\[\]{}«»\-]+")
_LATIN_DIGITS = re.compile(r"[A-Za-z0-9]+")
_SPACES = re.compile(r"\s+")


def normalize(text: str) -> str:
    text = "".join(_MAP.get(ch, ch) for ch in text)
    text = _PUNCT.sub(" ", text)
    text = _LATIN_DIGITS.sub(" ", text)
    return _SPACES.sub(" ", text).strip()
