"""Studio's UI language.

English is the source language. Translations live in ``translations/tunehive_<lang>.ts``
(edited by hand or with Qt Linguist, refreshed with ``scripts/update_translations.py``).
The compiled ``.qm`` file Qt loads is not kept in the repository, where a binary file
can't be merged: Studio compiles it with Qt's ``lrelease`` the first time it needs it,
into the user's Tunehive folder, keyed by the ``.ts`` file's hash. The UI language also
sets the number format, so a Turkish UI writes "1,18" and an English one "1.18".
"""

import hashlib
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import PySide6
from PySide6.QtCore import QLibraryInfo, QLocale, QTranslator
from PySide6.QtWidgets import QApplication

from tunehive.core.identity import tunehive_home

TRANSLATIONS_DIR = Path(__file__).parent / "translations"
SUPPORTED_LANGUAGES = ("en", "tr")
LANGUAGE_ENV = "TUNEHIVE_LANG"
CACHE_DIR = "translations"
LRELEASE_TIMEOUT = 60.0

logger = logging.getLogger(__name__)
_installed: list[QTranslator] = []


def lrelease() -> Path | None:
    """Qt's translation compiler, shipped inside the PySide6 package."""
    folder = Path(PySide6.__file__).parent
    for name in ("lrelease.exe", "lrelease"):
        if (folder / name).is_file():
            return folder / name
    return None


def compiled_translation(language: str) -> Path | None:
    """The ``.qm`` file for ``language``, compiled from its ``.ts`` file if needed.

    None (the UI stays in English) if there is no translation or it can't be compiled.
    """
    source = TRANSLATIONS_DIR / f"tunehive_{language}.ts"
    compiler = lrelease()
    if not source.is_file() or compiler is None:
        return None
    digest = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    target = tunehive_home() / CACHE_DIR / f"tunehive_{language}-{digest}.qm"
    if target.is_file():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(f".{os.getpid()}.part")
    kwargs: dict[str, Any] = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    try:
        subprocess.run(
            [str(compiler), "-silent", str(source), "-qm", str(partial)],
            check=True,
            capture_output=True,
            timeout=LRELEASE_TIMEOUT,
            **kwargs,
        )
        partial.replace(target)  # atomic: two Studios starting at once both get a whole file
    except (OSError, subprocess.SubprocessError):
        logger.warning("could not compile the %s translation", language, exc_info=True)
        partial.unlink(missing_ok=True)
        return None
    return target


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

    candidates: list[tuple[Path, str]] = []
    compiled = compiled_translation(language)
    if compiled is not None:
        candidates.append((compiled.parent, compiled.name))
    # Qt's own strings: standard dialog buttons, file dialogs.
    qt_translations = Path(QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath))
    candidates.append((qt_translations, f"qtbase_{language}"))
    for folder, name in candidates:
        translator = QTranslator(app)
        if translator.load(name, str(folder)):
            app.installTranslator(translator)
            _installed.append(translator)
