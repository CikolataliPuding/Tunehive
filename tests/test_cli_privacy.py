"""`tunehive privacy`: scan, save a profile, write a masked copy."""

import json
from pathlib import Path

import pytest

from tunehive.cli import main
from tunehive.core.datasets.loading import read_jsonl

ROWS = [
    {"instruction": "Ahmet Kaya'yı 0532 123 45 67 numarasından arayın.", "output": "Aradım."},
    {"instruction": "Fatura ahmet@firma.com adresine gitsin.", "output": "Gönderildi."},
]


def test_scan_profile_and_mask(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    project = tmp_path / "proj"
    assert main(["init", str(project)]) == 0
    source = tmp_path / "talepler.jsonl"
    source.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in ROWS), encoding="utf-8")
    names = tmp_path / "isimler.txt"
    names.write_text("Ahmet Kaya\n", encoding="utf-8")
    capsys.readouterr()

    assert main(["privacy", "scan", str(source)]) == 0
    out = capsys.readouterr().out
    assert "email: 1 found in 1 rows -> keep" in out
    assert "[0532 123 45 67]" in out

    p = ["--project", str(project)]
    profile = [
        "privacy",
        "profile",
        "Talepler",
        "--mask",
        "email,phone,kisi",
        "--style",
        "pseudonym",
    ]
    assert main([*profile, "--words", f"kisi={names}", *p]) == 0
    assert main(["privacy", "profiles", *p]) == 0
    assert "Talepler  (email: mask, phone: mask, kisi: mask)" in capsys.readouterr().out

    assert main(["privacy", "mask", str(source), "--profile", "talepler", *p]) == 0
    out = capsys.readouterr().out
    assert "Rows left out: 0 of 2." in out
    rows = read_jsonl(project / "data" / "talepler-masked.jsonl")
    assert rows[0]["instruction"] == "[KISI_1]'yı [PHONE_1] numarasından arayın."
    assert rows[1]["instruction"] == "Fatura [EMAIL_1] adresine gitsin."


def test_a_bad_detector_is_a_plain_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    project = tmp_path / "proj"
    assert main(["init", str(project)]) == 0
    args = ["privacy", "profile", "X", "--mask", "telefon", "--project", str(project)]
    assert main(args) != 0
    assert "There is no detector 'telefon'." in capsys.readouterr().err
