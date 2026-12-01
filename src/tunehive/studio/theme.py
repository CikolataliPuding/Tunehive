"""Studio's light theme: warm light-gray canvas, white cards, one honey accent.

All colors live in :data:`COLORS` so widgets that paint by hand (charts, avatars,
progress bars) use the same values as the stylesheet.
"""

from PySide6.QtGui import QColor, QFont, QPalette
from PySide6.QtWidgets import QApplication

COLORS: dict[str, str] = {
    "canvas": "#F6F5F2",
    "card": "#FFFFFF",
    "border": "#E7E4DE",
    "border_strong": "#D6D1C8",
    "text": "#1F1E1C",
    "text_secondary": "#6B6760",
    "text_muted": "#9A958C",
    "accent": "#B8551A",
    "accent_hover": "#A14A16",
    "accent_soft": "#F8E9DD",
    "topbar": "#1E1B17",
    "topbar_text": "#F4F1EC",
    "topbar_muted": "#B5AEA3",
    "topbar_control": "#2C2822",
    "success": "#2E7D4F",
    "success_soft": "#E4F3EA",
    "danger": "#B42318",
    "danger_soft": "#FCE9E7",
    "warning": "#9A6700",
    "warning_soft": "#FFF4D6",
    "info": "#1F5FBF",
    "info_soft": "#E5EEFB",
}

STATUS_COLORS: dict[str, tuple[str, str]] = {
    "finished": (COLORS["success"], COLORS["success_soft"]),
    "running": (COLORS["info"], COLORS["info_soft"]),
    "failed": (COLORS["danger"], COLORS["danger_soft"]),
    "cancelled": (COLORS["text_secondary"], COLORS["canvas"]),
    "unknown": (COLORS["text_secondary"], COLORS["canvas"]),
    # Evaluation: how the candidate answered a question compared with before.
    "improved": (COLORS["success"], COLORS["success_soft"]),
    "regressed": (COLORS["danger"], COLORS["danger_soft"]),
    "unchanged": (COLORS["text_secondary"], COLORS["canvas"]),
}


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
QPushButton#HubButton:hover {{ background: #38332B; color: {c["topbar_text"]}; }}
QPushButton#HubButton[state="connected"] {{ color: #8FD3A8; }}
QPushButton#HubButton[state="error"] {{ color: #F0A39A; }}
QLabel#Brand {{ font-size: 12pt; font-weight: 600; }}
QComboBox#AssistantSelector {{
    background: {c["topbar_control"]}; color: {c["topbar_text"]};
    border: 1px solid #3B362E; border-radius: 6px; padding: 4px 10px; min-width: 200px;
}}
QComboBox#AssistantSelector QAbstractItemView {{
    background: {c["card"]}; color: {c["text"]}; selection-background-color: {c["accent_soft"]};
    selection-color: {c["text"]};
}}
QPushButton#TopBarButton {{
    background: {c["topbar_control"]}; color: {c["topbar_text"]};
    border: 1px solid #3B362E; border-radius: 6px; padding: 4px 10px;
}}
QPushButton#TopBarButton:hover {{ background: #38332B; }}
QLabel#Avatar {{
    background: #F2C14E; color: #3D2B00; border-radius: 14px;
    font-weight: 600; font-size: 9pt;
}}

QWidget#Sidebar {{ background: {c["canvas"]}; border-right: 1px solid {c["border"]}; }}
QLabel#SectionLabel {{
    color: {c["text_muted"]}; font-size: 8pt; font-weight: 600; letter-spacing: 1px;
}}
QPushButton#StepButton {{
    text-align: left; padding: 8px 10px; border: none; border-radius: 8px;
    background: transparent; color: {c["text_secondary"]};
}}
QPushButton#StepButton:hover {{ background: #EFEDE8; }}
QPushButton#StepButton:checked {{
    background: {c["card"]}; color: {c["text"]}; font-weight: 600;
    border: 1px solid {c["border"]};
}}
QPushButton#StepButton:disabled {{ color: {c["text_muted"]}; }}
QLabel#RecentRun {{ color: {c["text_secondary"]}; padding: 2px 10px; }}
QPushButton#RecentRun {{
    text-align: left; padding: 3px 10px; border: none; border-radius: 6px;
    background: transparent; color: {c["text_secondary"]};
}}
QPushButton#RecentRun:hover {{ background: #EFEDE8; color: {c["text"]}; }}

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
QLabel#Badge {{
    border-radius: 8px; padding: 2px 8px; font-size: 8pt; font-weight: 600;
}}

QPushButton {{
    background: {c["card"]}; border: 1px solid {c["border_strong"]}; border-radius: 8px;
    padding: 6px 14px;
}}
QPushButton:hover {{ background: #F1EFEA; }}
QPushButton:pressed {{ background: #E9E6E0; }}
QPushButton#Primary {{ background: {c["accent"]}; color: white; border: 1px solid {c["accent"]}; }}
QPushButton#Primary:hover {{ background: {c["accent_hover"]}; }}
QPushButton#Danger {{ color: {c["danger"]}; border: 1px solid #F0B8B2; }}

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
    background: #EFEDE8; border: none; border-radius: 4px; max-height: 8px; text-align: center;
}}
QProgressBar::chunk {{ background: {c["accent"]}; border-radius: 4px; }}
QScrollBar:vertical {{ background: transparent; width: 8px; margin: 0; }}
QScrollBar::handle:vertical {{
    background: {c["border_strong"]}; border-radius: 4px; min-height: 24px;
}}
QScrollBar::handle:vertical:hover {{ background: {c["text_muted"]}; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: transparent; }}
QToolTip {{ background: {c["card"]}; color: {c["text"]}; border: 1px solid {c["border"]}; }}
"""


def apply_theme(app: QApplication) -> None:
    """Apply the light theme to the whole application."""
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
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#FFFFFF"))
    palette.setColor(QPalette.ColorRole.PlaceholderText, QColor(COLORS["text_muted"]))
    app.setPalette(palette)
    app.setStyleSheet(stylesheet())
