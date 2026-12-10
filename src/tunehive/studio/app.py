"""Entry point: ``tunehive-studio``."""

import os
import sys
from pathlib import Path

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from tunehive.core.identity import load_or_create_identity, tunehive_home
from tunehive.studio.i18n import choose_language, install_language
from tunehive.studio.logo import logo_icon
from tunehive.studio.main_window import MainWindow
from tunehive.studio.theme import THEME_KEY, apply_theme, choose_theme

APP_USER_MODEL_ID = "Tunehive.Studio"
STUDIO_LOG = "studio.log"
MAX_LOG_BYTES = 5 * 1024 * 1024


def use_own_taskbar_entry() -> None:
    """On Windows, group Studio's windows under its own taskbar entry and icon.

    Without an app ID, Windows files the window under ``python.exe`` and shows
    Python's icon in the taskbar, whatever the window icon is."""
    if sys.platform != "win32":
        return
    import ctypes
    from contextlib import suppress

    with suppress(AttributeError, OSError):  # an unusual Windows: the icon is cosmetic
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_USER_MODEL_ID)


def use_log_for_missing_streams(home: Path | None = None) -> Path | None:
    """Give Studio a stdout and stderr when it runs without a console (``pythonw``, as
    the installed Studio does), writing to ``studio.log`` in the Tunehive home.

    Without a console both are None. Libraries that print progress there (the
    Hugging Face ``datasets`` progress bars, through tqdm) then fail half way while
    holding tqdm's lock; when Python later cleans up such a bar on the UI thread, it
    waits for that lock forever and Studio stops responding. Returns the log's path,
    or None when both streams exist.
    """
    if sys.stdout is not None and sys.stderr is not None:
        return None
    path = (home or tunehive_home()) / STUDIO_LOG
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.stat().st_size > MAX_LOG_BYTES:
        path.replace(path.with_suffix(".log.old"))  # keep one older log
    stream = open(path, "a", encoding="utf-8", buffering=1)  # noqa: SIM115 (kept open)
    if sys.stdout is None:
        sys.stdout = stream
    if sys.stderr is None:
        sys.stderr = stream
    return path


def main(argv: list[str] | None = None) -> int:
    use_log_for_missing_streams()
    # Progress bars of the Hugging Face libraries go to a terminal nobody sees in Studio.
    for name in ("HF_DATASETS_DISABLE_PROGRESS_BARS", "HF_HUB_DISABLE_PROGRESS_BARS"):
        os.environ.setdefault(name, "1")
    use_own_taskbar_entry()
    app = QApplication(argv if argv is not None else sys.argv)
    app.setOrganizationName("Tunehive")
    app.setApplicationName("Studio")
    app.setWindowIcon(logo_icon())
    settings = QSettings()
    saved_theme = settings.value(THEME_KEY)
    apply_theme(app, choose_theme(saved_theme if isinstance(saved_theme, str) else None))
    preferred = settings.value("language")
    install_language(app, choose_language(preferred if isinstance(preferred, str) else None))

    window = MainWindow(load_or_create_identity(), settings)
    window.restore_last_project()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
