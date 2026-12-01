"""Studio's UI language.

English is the source language. Translations live in ``translations/tunehive_<lang>.ts``
(edited by hand or with Qt Linguist) and are compiled to ``.qm`` with
``scripts/update_translations.py``. The UI language also sets the number format, so a
Turkish UI writes "1,18" and an English one "1.18".
"""

import os
from pathlib import Path

from PySide6.QtCore import QLibraryInfo, QLocale, QTranslator
from PySide6.QtWidgets import QApplication

TRANSLATIONS_DIR = Path(__file__).parent / "translations"
SUPPORTED_LANGUAGES = ("en", "tr")
LANGUAGE_ENV = "TUNEHIVE_LANG"

_installed: list[QTranslator] = []


def choose_language(preferred: str | None = None) -> str:
    """``$TUNEHIVE_LANG``, then ``preferred``, then the system language, else English."""
    for candidate in (os.environ.get(LANGUAGE_ENV), preferred, QLocale.system().name()):
        if candidate:
            code = candidate.split("_")[0].lower()
            if code in SUPPORTED_LANGUAGES:
                return code
    return "en"


def install_language(app: QApplication, language: str) -> None:
    """Install Tunehive's and Qt's own translations, and the matching number format."""
    for translator in _installed:
        app.removeTranslator(translator)
    _installed.clear()

    locale = QLocale(language)
    QLocale.setDefault(locale)
    if language == "en":
        return

    candidates = [
        (TRANSLATIONS_DIR, f"tunehive_{language}"),
        # Qt's own strings: standard dialog buttons, file dialogs.
        (Path(QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)), f"qtbase_{language}"),
    ]
    for folder, name in candidates:
        translator = QTranslator(app)
        if translator.load(name, str(folder)):
            app.installTranslator(translator)
            _installed.append(translator)
