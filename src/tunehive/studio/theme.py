"""Studio's themes: a navy dark theme (default) and a warm light theme.

All colors live in :data:`COLORS` so widgets that paint by hand (charts, avatars,
progress bars) use the same values as the stylesheet. The theme is chosen once at
startup (``$TUNEHIVE_THEME``, then the saved setting); switching needs a restart.
"""

import os
from typing import Literal

from PySide6.QtGui import QColor, QFont, QPalette
from PySide6.QtWidgets import QApplication

ThemeName = Literal["dark", "light"]
THEMES: tuple[ThemeName, ...] = ("dark", "light")
THEME_ENV = "TUNEHIVE_THEME"
THEME_KEY = "theme"
"""QSettings key of the saved theme."""
DEFAULT_THEME: ThemeName = "dark"

LIGHT: dict[str, str] = {
    "canvas": "#F6F5F2",
    "card": "#FFFFFF",
    "border": "#E7E4DE",
    "border_strong": "#D6D1C8",
    "hover": "#EFEDE8",
    "pressed": "#E9E6E0",
    "text": "#1F1E1C",
    "text_secondary": "#6B6760",
    "text_muted": "#9A958C",
    "accent": "#B8551A",
    "accent_hover": "#A14A16",
    "accent_soft": "#F8E9DD",
    "on_accent": "#FFFFFF",
    "topbar": "#1E1B17",
    "topbar_text": "#F4F1EC",
    "topbar_muted": "#B5AEA3",
    "topbar_control": "#2C2822",
    "topbar_border": "#3B362E",
    "topbar_hover": "#38332B",
    "hub_connected": "#8FD3A8",
    "hub_error": "#F0A39A",
    "avatar": "#F2C14E",
    "on_avatar": "#3D2B00",
    "avatar_teal": "#2A9D97",
    "on_avatar_teal": "#FFFFFF",
    "avatar_blue": "#2F6FD0",
    "on_avatar_blue": "#FFFFFF",
    "avatar_violet": "#7A52C7",
    "on_avatar_violet": "#FFFFFF",
    "avatar_rose": "#C2416C",
    "on_avatar_rose": "#FFFFFF",
    "avatar_green": "#2E7D4F",
    "on_avatar_green": "#FFFFFF",
    "success": "#2E7D4F",
    "success_soft": "#E4F3EA",
    "danger": "#B42318",
    "danger_soft": "#FCE9E7",
    "danger_border": "#F0B8B2",
    "warning": "#9A6700",
    "warning_soft": "#FFF4D6",
    "info": "#1F5FBF",
    "info_soft": "#E5EEFB",
}

# Navy, not black: softer contrast for long sessions. Text is off-white, and the
# accent is a muted amber that reads well on navy without glowing.
DARK: dict[str, str] = {
    "canvas": "#0F1B2D",
    "card": "#16243A",
    "border": "#22334F",
    "border_strong": "#304566",
    "hover": "#1C2C46",
    "pressed": "#233654",
    "text": "#DDE4EE",
    "text_secondary": "#A2AFC3",
    "text_muted": "#74839A",
    "accent": "#D9904F",
    "accent_hover": "#E3A066",
    "accent_soft": "#283B5C",
    "on_accent": "#1A1207",
    "topbar": "#0A1424",
    "topbar_text": "#DDE4EE",
    "topbar_muted": "#8B99AF",
    "topbar_control": "#14223A",
    "topbar_border": "#263856",
    "topbar_hover": "#1B2C48",
    "hub_connected": "#8FD3A8",
    "hub_error": "#F0A39A",
    "avatar": "#E9B949",
    "on_avatar": "#2B1F00",
    "avatar_teal": "#5CC8C2",
    "on_avatar_teal": "#06302E",
    "avatar_blue": "#7DB2F5",
    "on_avatar_blue": "#0B2547",
    "avatar_violet": "#B79CF0",
    "on_avatar_violet": "#23124A",
    "avatar_rose": "#F09AB5",
    "on_avatar_rose": "#4A1226",
    "avatar_green": "#8FD3A8",
    "on_avatar_green": "#0E3320",
    "success": "#6CC995",
    "success_soft": "#163527",
    "danger": "#F08A7E",
    "danger_soft": "#3C1F25",
    "danger_border": "#6A3138",
    "warning": "#E6BC5C",
    "warning_soft": "#3A3119",
    "info": "#7DB2F5",
    "info_soft": "#182F4F",
}

PALETTES: dict[ThemeName, dict[str, str]] = {"dark": DARK, "light": LIGHT}

COLORS: dict[str, str] = dict(DARK)
"""The active palette. Updated in place by :func:`set_theme`, so importers see it."""

STATUS_COLORS: dict[str, tuple[str, str]] = {}


def _status_colors(c: dict[str, str]) -> dict[str, tuple[str, str]]:
    return {
        "finished": (c["success"], c["success_soft"]),
        "running": (c["info"], c["info_soft"]),
        "failed": (c["danger"], c["danger_soft"]),
        "cancelled": (c["text_secondary"], c["canvas"]),
        "unknown": (c["text_secondary"], c["canvas"]),
        # Evaluation: how the candidate answered a question compared with before.
        "improved": (c["success"], c["success_soft"]),
        "regressed": (c["danger"], c["danger_soft"]),
        "unchanged": (c["text_secondary"], c["canvas"]),
        # Registry: a version's way to publication.
        "local": (c["text_secondary"], c["canvas"]),
        "submitted": (c["info"], c["info_soft"]),
        "approved": (c["success"], c["success_soft"]),
        "rejected": (c["danger"], c["danger_soft"]),
        "published": (c["accent"], c["accent_soft"]),
        "retired": (c["text_secondary"], c["canvas"]),
        "rolled_back": (c["warning"], c["warning_soft"]),
    }


_current: list[ThemeName] = [DEFAULT_THEME]


def choose_theme(preferred: str | None = None) -> ThemeName:
    """``$TUNEHIVE_THEME``, then ``preferred`` (the saved setting), else dark."""
    for candidate in (os.environ.get(THEME_ENV), preferred):
        for theme in THEMES:
            if candidate == theme:
                return theme
    return DEFAULT_THEME


def set_theme(name: ThemeName) -> None:
    """Make ``name`` the active palette; call before building widgets."""
    COLORS.clear()
    COLORS.update(PALETTES[name])
    STATUS_COLORS.clear()
    STATUS_COLORS.update(_status_colors(COLORS))
    _current[0] = name


def current_theme() -> ThemeName:
    return _current[0]


set_theme(DEFAULT_THEME)


def stylesheet() -> str:
    c = COLORS
    return f"""
QWidget {{ color: {c["text"]}; }}
QMainWindow, QWidget#Canvas, QScrollArea#Canvas > QWidget > QWidget {{ background: {c["canvas"]}; }}
QScrollArea {{ border: none; background: transparent; }}

QWidget#TopBar {{ background: {c["topbar"]}; }}
QWidget#TopBar QLabel {{ color: {c["topbar_text"]}; }}
QLabel#TopBarMuted {{ color: {c["topbar_muted"]}; }}
QPushButton#HubButton {{
    background: transparent; border: none; padding: 4px 8px; border-radius: 6px;
    color: {c["topbar_muted"]};
}}
QPushButton#HubButton:hover {{ background: {c["topbar_hover"]}; color: {c["topbar_text"]}; }}
QPushButton#HubButton[state="connected"] {{ color: {c["hub_connected"]}; }}
QPushButton#HubButton[state="error"] {{ color: {c["hub_error"]}; }}
QLabel#Brand {{ font-size: 12pt; font-weight: 600; }}
QComboBox#AssistantSelector {{
    background: {c["topbar_control"]}; color: {c["topbar_text"]};
    border: 1px solid {c["topbar_border"]}; border-radius: 6px; padding: 4px 10px; min-width: 200px;
}}
QComboBox#AssistantSelector QAbstractItemView {{
    background: {c["card"]}; color: {c["text"]}; selection-background-color: {c["accent_soft"]};
    selection-color: {c["text"]};
}}
QPushButton#TopBarButton {{
    background: {c["topbar_control"]}; color: {c["topbar_text"]};
    border: 1px solid {c["topbar_border"]}; border-radius: 6px; padding: 4px 10px;
}}
QPushButton#TopBarButton:hover {{ background: {c["topbar_hover"]}; }}
QPushButton#PresetButton {{
    background: {c["card"]}; border: 1px solid {c["border_strong"]}; border-radius: 8px;
    padding: 10px 14px; font-weight: 600;
}}
QPushButton#PresetButton:hover {{ background: {c["hover"]}; }}
QPushButton#PresetButton:checked {{
    background: {c["accent_soft"]}; border: 2px solid {c["accent"]}; color: {c["text"]};
}}
QPushButton#LinkButton {{
    background: transparent; border: none; color: {c["accent"]}; padding: 4px 0;
    font-weight: 600;
}}
QPushButton#LinkButton:hover {{ text-decoration: underline; }}
QLabel#Avatar, QPushButton#Avatar {{
    background: {c["avatar"]}; color: {c["on_avatar"]}; border-radius: 14px;
    font-weight: 600; font-size: 9pt; border: none; padding: 0;
}}

QWidget#Sidebar {{ background: {c["canvas"]}; border-right: 1px solid {c["border"]}; }}
QLabel#SectionLabel {{
    color: {c["text_muted"]}; font-size: 8pt; font-weight: 600; letter-spacing: 1px;
}}
QPushButton#StepButton {{
    text-align: left; padding: 8px 10px; border: none; border-radius: 8px;
    background: transparent; color: {c["text_secondary"]};
}}
QPushButton#StepButton:hover {{ background: {c["hover"]}; }}
QPushButton#StepButton:checked {{
    background: {c["card"]}; color: {c["text"]}; font-weight: 600;
    border: 1px solid {c["border"]};
}}
QPushButton#StepButton:disabled {{ color: {c["text_muted"]}; }}
QWidget#TabRow {{ background: {c["canvas"]}; border-bottom: 1px solid {c["border"]}; }}
QPushButton#TabButton {{
    padding: 10px 14px 8px 14px; border: none; border-bottom: 2px solid transparent;
    background: transparent; color: {c["text_secondary"]};
}}
QPushButton#TabButton:hover {{ color: {c["text"]}; }}
QPushButton#TabButton:checked {{
    color: {c["text"]}; font-weight: 600; border-bottom: 2px solid {c["accent"]};
}}
QDialog#Palette {{ background: {c["card"]}; border: 1px solid {c["border_strong"]}; }}
QDialog#Palette QListWidget::item:selected {{
    background: {c["hover"]}; border-left: 3px solid {c["accent"]};
}}
QLabel#RecentRun {{ color: {c["text_secondary"]}; padding: 2px 10px; }}
QPushButton#RecentRun {{
    text-align: left; padding: 3px 10px; border: none; border-radius: 6px;
    background: transparent; color: {c["text_secondary"]};
}}
QPushButton#RecentRun:hover {{ background: {c["hover"]}; color: {c["text"]}; }}

QFrame#Card {{ background: {c["card"]}; border: 1px solid {c["border"]}; border-radius: 10px; }}
QLabel#PageTitle {{ font-size: 18pt; font-weight: 600; }}
QLabel#PageSubtitle, QLabel#Secondary {{ color: {c["text_secondary"]}; }}
QLabel#Muted {{ color: {c["text_muted"]}; }}
QLabel#CardLabel {{ color: {c["text_secondary"]}; font-size: 9pt; }}
QLabel#CardValue {{ font-size: 11pt; font-weight: 600; }}
QLabel#CardTitle {{ font-size: 11pt; font-weight: 600; }}
QLabel#BigNumber {{ font-size: 22pt; font-weight: 600; }}
QLabel#EmptyTitle {{ font-size: 12pt; font-weight: 600; }}
QLabel#ErrorText {{ color: {c["danger"]}; }}
QLabel#WarningText {{ color: {c["warning"]}; }}
QLabel#Badge {{
    border-radius: 8px; padding: 2px 8px; font-size: 8pt; font-weight: 600;
}}

QPushButton {{
    background: {c["card"]}; border: 1px solid {c["border_strong"]}; border-radius: 8px;
    padding: 6px 14px;
}}
QPushButton:hover {{ background: {c["hover"]}; }}
QPushButton:pressed {{ background: {c["pressed"]}; }}
QPushButton#Primary {{
    background: {c["accent"]}; color: {c["on_accent"]}; border: 1px solid {c["accent"]};
}}
QPushButton#Primary:hover {{ background: {c["accent_hover"]}; }}
QPushButton:disabled {{ color: {c["text_muted"]}; border-color: {c["border"]}; }}
QPushButton#Primary:disabled {{
    background: {c["border_strong"]}; color: {c["text_muted"]}; border-color: {c["border_strong"]};
}}
QPushButton#Danger {{ color: {c["danger"]}; border: 1px solid {c["danger_border"]}; }}

QLineEdit, QPlainTextEdit {{
    background: {c["card"]}; border: 1px solid {c["border_strong"]}; border-radius: 8px;
    padding: 6px 8px; selection-background-color: {c["accent_soft"]}; selection-color: {c["text"]};
}}
QLineEdit:focus, QPlainTextEdit:focus {{ border: 1px solid {c["accent"]}; }}

QTableWidget {{
    background: {c["card"]}; border: none; gridline-color: transparent;
    selection-background-color: {c["accent_soft"]}; selection-color: {c["text"]};
}}
QTableWidget::item {{ padding: 6px; border-bottom: 1px solid {c["border"]}; }}
QHeaderView::section {{
    background: {c["card"]}; color: {c["text_muted"]}; border: none;
    border-bottom: 1px solid {c["border"]}; padding: 6px; font-size: 9pt; font-weight: 600;
}}
QProgressBar {{
    background: {c["hover"]}; border: none; border-radius: 4px; max-height: 8px; text-align: center;
}}
QProgressBar::chunk {{ background: {c["accent"]}; border-radius: 4px; }}
QScrollBar:vertical {{ background: transparent; width: 8px; margin: 0; }}
QScrollBar::handle:vertical {{
    background: {c["border_strong"]}; border-radius: 4px; min-height: 24px;
}}
QScrollBar::handle:vertical:hover {{ background: {c["text_muted"]}; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: transparent; }}
QComboBox QAbstractItemView {{
    background: {c["card"]}; color: {c["text"]}; border: 1px solid {c["border"]};
    selection-background-color: {c["accent_soft"]}; selection-color: {c["text"]};
}}
QDialog, QMessageBox {{ background: {c["canvas"]}; }}
QToolTip {{ background: {c["card"]}; color: {c["text"]}; border: 1px solid {c["border"]}; }}
"""


def apply_theme(app: QApplication, name: ThemeName = DEFAULT_THEME) -> None:
    """Apply a theme to the whole application; call before building widgets."""
    set_theme(name)
    app.setStyle("Fusion")  # consistent rendering across Windows, macOS and Linux
    font = QFont("Segoe UI")
    font.setStyleHint(QFont.StyleHint.SansSerif)
    font.setPointSize(10)
    app.setFont(font)

    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor(COLORS["canvas"]))
    palette.setColor(QPalette.ColorRole.Base, QColor(COLORS["card"]))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor(COLORS["canvas"]))
    palette.setColor(QPalette.ColorRole.Text, QColor(COLORS["text"]))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(COLORS["text"]))
    palette.setColor(QPalette.ColorRole.Button, QColor(COLORS["card"]))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(COLORS["text"]))
    palette.setColor(QPalette.ColorRole.Highlight, QColor(COLORS["accent"]))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor(COLORS["on_accent"]))
    palette.setColor(QPalette.ColorRole.PlaceholderText, QColor(COLORS["text_muted"]))
    palette.setColor(QPalette.ColorRole.ToolTipBase, QColor(COLORS["card"]))
    palette.setColor(QPalette.ColorRole.ToolTipText, QColor(COLORS["text"]))
    palette.setColor(QPalette.ColorRole.Link, QColor(COLORS["info"]))
    app.setPalette(palette)
    app.setStyleSheet(stylesheet())
