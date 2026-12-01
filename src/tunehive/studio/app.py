"""Entry point: ``tunehive-studio``."""

import sys

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from tunehive.core.identity import load_or_create_identity
from tunehive.studio.i18n import choose_language, install_language
from tunehive.studio.main_window import MainWindow
from tunehive.studio.theme import apply_theme


def main(argv: list[str] | None = None) -> int:
    app = QApplication(argv if argv is not None else sys.argv)
    app.setOrganizationName("Tunehive")
    app.setApplicationName("Studio")
    apply_theme(app)
    settings = QSettings()
    preferred = settings.value("language")
    install_language(app, choose_language(preferred if isinstance(preferred, str) else None))

    window = MainWindow(load_or_create_identity(), settings)
    window.restore_last_project()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
