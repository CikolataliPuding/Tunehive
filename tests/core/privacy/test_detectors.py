"""Detectors: check digits keep ordinary numbers from being taken for personal data."""

import pytest

from tunehive.core.privacy.detectors import (
    BUILT_IN,
    FINDERS,
    find_all,
    iban_is_valid,
    id_number_is_valid,
    luhn_is_valid,
    word_finder,
)


def found(text: str) -> list[tuple[str, str]]:
    matches = find_all(text, [(name, FINDERS[name]) for name in BUILT_IN])
    return [(m.detector, m.value) for m in matches]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Yazın: ayse.yilmaz@firma.com.tr.", ("email", "ayse.yilmaz@firma.com.tr")),
        ("Ara: 0532 123 45 67", ("phone", "0532 123 45 67")),
        ("Santral +90 (212) 555 01 02", ("phone", "+90 (212) 555 01 02")),
        ("TC: 10000000146", ("id_number", "10000000146")),
        ("IBAN TR33 0006 1005 1978 6457 8413 26 ile", ("iban", "TR33 0006 1005 1978 6457 8413 26")),
        ("Kart 4111 1111 1111 1111", ("card", "4111 1111 1111 1111")),
        ("Sunucu 192.168.1.20 yanıt vermiyor", ("ip", "192.168.1.20")),
        ("Bkz. https://firma.com/yardim?id=3.", ("url", "https://firma.com/yardim?id=3")),
    ],
)
def test_each_kind_is_found(text: str, expected: tuple[str, str]) -> None:
    assert found(text) == [expected]


@pytest.mark.parametrize(
    "text",
    [
        "Sipariş 12345678901 kargoda",  # 11 digits, but not a valid ID number
        "Parça no 4111 1111 1111 1112",  # fails the Luhn check
        "Sürüm 1.2.3.4000 ve 300.1.1.1",  # not IP addresses
        "TR00 0000 0000 0000 0000 0000 00",  # fails the IBAN check
        "Basınç 10 bar, sıcaklık 85 derece",
    ],
)
def test_ordinary_numbers_are_left_alone(text: str) -> None:
    assert found(text) == []


def test_check_digits() -> None:
    assert id_number_is_valid("10000000146")
    assert not id_number_is_valid("10000000147")
    assert not id_number_is_valid("01234567890")
    assert iban_is_valid("TR330006100519786457841326")
    assert not iban_is_valid("TR330006100519786457841327")
    assert luhn_is_valid("4111111111111111")
    assert not luhn_is_valid("4111111111111112")


def test_a_card_number_is_not_also_a_phone_number() -> None:
    assert [kind for kind, _ in found("Kart: 5555555555554444")] == ["card"]


def test_word_lists_match_whole_words_longest_first() -> None:
    finder = word_finder(["Ayşe", "Ayşe Yılmaz", "  "])
    assert finder is not None
    text = "AYŞE YILMAZ geldi, Ayşegül gelmedi, ayşe de geldi."
    matches = find_all(text, [("names", finder)])
    assert [m.value for m in matches] == ["AYŞE YILMAZ", "ayşe"]
    assert word_finder([" ", ""]) is None
