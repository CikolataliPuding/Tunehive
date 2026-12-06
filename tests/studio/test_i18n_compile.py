"""Studio compiles its translations itself, so no binary .qm file lives in the repository."""

import shutil
from pathlib import Path

import pytest
from PySide6.QtCore import QCoreApplication
from PySide6.QtWidgets import QApplication

from tunehive.studio import i18n


def test_turkish_is_compiled_once_and_used(qapp: QApplication, isolated_home: Path) -> None:
    first = i18n.compiled_translation("tr")
    assert first is not None
    assert first.parent == isolated_home / i18n.CACHE_DIR
    built = first.stat().st_mtime_ns
    assert i18n.compiled_translation("tr") == first
    assert first.stat().st_mtime_ns == built  # reused, not compiled again

    i18n.install_language(qapp, "tr")
    try:
        assert QCoreApplication.translate("QuestionsPage", "Approve") == "Onayla"
    finally:
        i18n.install_language(qapp, "en")
    assert QCoreApplication.translate("QuestionsPage", "Approve") == "Approve"


def test_a_changed_translation_file_is_compiled_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "translations"
    folder.mkdir()
    shutil.copy(i18n.TRANSLATIONS_DIR / "tunehive_tr.ts", folder / "tunehive_tr.ts")
    monkeypatch.setattr(i18n, "TRANSLATIONS_DIR", folder)
    before = i18n.compiled_translation("tr")
    source = folder / "tunehive_tr.ts"
    source.write_text(source.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    after = i18n.compiled_translation("tr")
    assert before is not None
    assert after is not None
    assert after != before


def test_no_compiler_or_no_translation_means_english(monkeypatch: pytest.MonkeyPatch) -> None:
    assert i18n.compiled_translation("de") is None
    monkeypatch.setattr(i18n, "lrelease", lambda: None)
    assert i18n.compiled_translation("tr") is None


def test_the_repository_keeps_no_compiled_translations() -> None:
    assert not list(i18n.TRANSLATIONS_DIR.glob("*.qm"))
    ts = (i18n.TRANSLATIONS_DIR / "tunehive_tr.ts").read_text(encoding="utf-8")
    assert "<location" not in ts  # line numbers made every branch conflict here
