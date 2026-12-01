"""Language-neutral text normalization shared by splitting and evaluation.

Unicode-aware on purpose: Turkish and other non-ASCII letters must survive. Many
English-centric tools (for example ``rouge-score``'s default tokenizer) drop them.
"""

import re
import unicodedata

_WORD = re.compile(r"\w+")


def normalize_text(text: str) -> str:
    """NFKC, casefold and collapsed whitespace. 'İstanbul' and 'istanbul' match."""
    folded = unicodedata.normalize("NFKC", text).casefold()
    # casefold('İ') is 'i' + COMBINING DOT ABOVE; treat it as a plain 'i'.
    folded = folded.replace("i̇", "i")
    return " ".join(folded.split())


def words(text: str) -> list[str]:
    """Word tokens of the normalized text (letters and digits in any script)."""
    return _WORD.findall(normalize_text(text))
