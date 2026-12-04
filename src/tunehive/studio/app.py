"""Entry point: ``tunehive-studio``."""

import sys

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from tunehive.core.identity import load_or_create_identity
from tunehive.studio.i18n import choose_language, install_language
from tunehive.studio.logo import logo_icon
from tunehive.studio.main_window import MainWindow
from tunehive.studio.theme import THEME_KEY, apply_theme, choose_theme

APP_USER_MODEL_ID = "Tunehive.Studio"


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


def main(argv: list[str] | None = None) -> int:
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
