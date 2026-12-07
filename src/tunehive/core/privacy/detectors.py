"""Finding personal data in text: e-mail addresses, phone numbers, ID numbers and more.

Each detector finds candidate spans with a simple pattern and, where the format has
one, checks them with its check digit (Turkish ID number, IBAN, card number), so
ordinary numbers are not taken for personal data. People add their own detectors: a
pattern, or a list of words (names, customer codes, project names).

What counts as personal data depends on the project, so nothing here decides what is
masked: :mod:`tunehive.core.privacy.masking` does what the masking profile says.
"""

import ipaddress
import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

EMAIL = "email"
URL = "url"
IBAN = "iban"
CARD = "card"
ID_NUMBER = "id_number"
IP = "ip"
PHONE = "phone"
BUILT_IN = (EMAIL, URL, IBAN, CARD, ID_NUMBER, IP, PHONE)
"""Built-in detectors, in priority order: where two find overlapping text, the earlier
wins (a card number is not also a phone number)."""

DEFAULT_TAGS = {
    EMAIL: "EMAIL",
    URL: "URL",
    IBAN: "IBAN",
    CARD: "CARD",
    ID_NUMBER: "ID_NUMBER",
    IP: "IP",
    PHONE: "PHONE",
}

_EMAIL = re.compile(r"[\w.+-]{1,64}@[\w-]{1,63}\.[\w.-]{2,190}")
_URL = re.compile(r"\b(?:https?://|www\.)[^\s<>\"'()]{2,2000}", re.IGNORECASE)
_IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]){11,34}", re.IGNORECASE)
_CARD = re.compile(r"(?<!\d)\d(?:[ -]?\d){12,18}(?!\d)")
_ID_NUMBER = re.compile(r"(?<!\d)[1-9]\d{10}(?!\d)")
_IPV4 = re.compile(r"(?<![\d.])\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}(?![\d.])")
_PHONE = re.compile(
    r"(?<![\w+])(?:\+\d{1,3}[ .-]?)?\(?\d{3,4}\)?"
    r"[ .-]?\d{3}[ .-]?\d{2}[ .-]?\d{2}(?!\w)"
)
_TRAILING = ".,;:!?"
CARD_FIRST_DIGITS = "234569"


@dataclass(frozen=True)
class Match:
    detector: str
    start: int
    end: int
    value: str


Finder = Callable[[str], Iterator[tuple[int, int]]]


def _digits(value: str) -> str:
    return "".join(c for c in value if c.isdigit())


def _trimmed(text: str, start: int, end: int) -> tuple[int, int]:
    while end > start and text[end - 1] in _TRAILING:
        end -= 1
    return start, end


def find_emails(text: str) -> Iterator[tuple[int, int]]:
    for m in _EMAIL.finditer(text):
        start, end = _trimmed(text, m.start(), m.end())
        if "." in text[text.index("@", start) : end]:
            yield start, end


def find_urls(text: str) -> Iterator[tuple[int, int]]:
    for m in _URL.finditer(text):
        yield _trimmed(text, m.start(), m.end())


def iban_is_valid(value: str) -> bool:
    """The ISO 13616 check: move the first four characters to the end, letters become
    numbers (A = 10), and the whole number modulo 97 is 1."""
    compact = value.replace(" ", "").upper()
    if not 15 <= len(compact) <= 34 or not compact.isalnum():
        return False
    moved = compact[4:] + compact[:4]
    number = "".join(str(int(c, 36)) for c in moved)
    return int(number) % 97 == 1


def find_ibans(text: str) -> Iterator[tuple[int, int]]:
    """IBANs, written together or in groups of four; the candidate is cut back from the
    end until the check passes, so a word right after it is not taken in."""
    for m in _IBAN.finditer(text):
        start, end = m.start(), m.end()
        while end - start >= 15:
            if iban_is_valid(text[start:end]):
                yield start, end
                break
            end -= 1
            while end > start and text[end - 1] == " ":
                end -= 1


def luhn_is_valid(digits: str) -> bool:
    total = 0
    for index, char in enumerate(reversed(digits)):
        value = int(char)
        if index % 2 == 1:
            value = value * 2 - 9 if value > 4 else value * 2
        total += value
    return total % 10 == 0


def find_cards(text: str) -> Iterator[tuple[int, int]]:
    """Card numbers: 13 to 19 digits that pass the Luhn check and start like a card
    network's numbers (2 to 6, or 9 for Troy)."""
    for m in _CARD.finditer(text):
        digits = _digits(m.group())
        if (
            13 <= len(digits) <= 19
            and digits[0] in CARD_FIRST_DIGITS
            and len(set(digits)) > 1
            and luhn_is_valid(digits)
        ):
            yield m.start(), m.end()


def id_number_is_valid(value: str) -> bool:
    """The Turkish identity number (T.C. kimlik no): 11 digits, the first not 0, the
    10th and 11th are check digits."""
    if len(value) != 11 or not value.isdigit() or value[0] == "0":
        return False
    d = [int(c) for c in value]
    tenth = ((d[0] + d[2] + d[4] + d[6] + d[8]) * 7 - (d[1] + d[3] + d[5] + d[7])) % 10
    return d[9] == tenth and d[10] == sum(d[:10]) % 10


def find_id_numbers(text: str) -> Iterator[tuple[int, int]]:
    for m in _ID_NUMBER.finditer(text):
        if id_number_is_valid(m.group()):
            yield m.start(), m.end()


def find_ips(text: str) -> Iterator[tuple[int, int]]:
    """IPv4 addresses (each part at most 255)."""
    for m in _IPV4.finditer(text):
        try:
            ipaddress.IPv4Address(m.group())
        except ValueError:
            continue
        yield m.start(), m.end()


def phone_is_likely(value: str) -> bool:
    """With a country code, 11 to 13 digits; starting with 0 or a bracket, 10 or 11;
    otherwise 10 digits written in groups, or together when they start like a Turkish
    number (2xx to 5xx). So an order number such as 12345678901 is not a phone."""
    digits = _digits(value)
    if value.startswith("+"):
        return 11 <= len(digits) <= 13
    if value[0] in "0(":
        return 10 <= len(digits) <= 11
    grouped = not value.isdigit()
    return len(digits) == 10 and (grouped or digits[0] in "2345")


def find_phones(text: str) -> Iterator[tuple[int, int]]:
    """Phone numbers, with or without a country code, written together or with spaces,
    dots, dashes or brackets (0532 123 45 67, +90 212 555 01 02, 5321234567)."""
    for m in _PHONE.finditer(text):
        if phone_is_likely(m.group()):
            yield m.start(), m.end()


FINDERS: dict[str, Finder] = {
    EMAIL: find_emails,
    URL: find_urls,
    IBAN: find_ibans,
    CARD: find_cards,
    ID_NUMBER: find_id_numbers,
    IP: find_ips,
    PHONE: find_phones,
}


def word_finder(words: Sequence[str]) -> Finder | None:
    """Whole-word, case-insensitive matches of any of ``words`` (longest first, so
    "Ayşe Yılmaz" wins over "Ayşe")."""
    terms = sorted({w.strip() for w in words if w.strip()}, key=len, reverse=True)
    if not terms:
        return None
    pattern = re.compile(
        r"(?<![\w@])(?:" + "|".join(re.escape(t) for t in terms) + r")(?![\w@])", re.IGNORECASE
    )

    def find(text: str) -> Iterator[tuple[int, int]]:
        for m in pattern.finditer(text):
            yield m.start(), m.end()

    return find


def pattern_finder(pattern: str) -> Finder:
    """Matches of a person's own regular expression (checked when the profile is made)."""
    compiled = re.compile(pattern)

    def find(text: str) -> Iterator[tuple[int, int]]:
        for m in compiled.finditer(text):
            if m.end() > m.start():
                yield m.start(), m.end()

    return find


def find_all(text: str, finders: Sequence[tuple[str, Finder]]) -> list[Match]:
    """Every match in ``text``, without overlaps: the earlier finder wins."""
    taken: list[tuple[int, int]] = []
    found: list[Match] = []
    for name, finder in finders:
        for start, end in finder(text):
            if any(start < e and s < end for s, e in taken):
                continue
            taken.append((start, end))
            found.append(Match(name, start, end, text[start:end]))
    found.sort(key=lambda m: m.start)
    return found
