"""The personal data check, opened from the dataset step."""

import json
from pathlib import Path

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QComboBox
from pytestqt.qtbot import QtBot

from tunehive.core.assistants.project import Project
from tunehive.core.datasets.loading import read_jsonl
from tunehive.core.identity import LocalIdentity
from tunehive.core.privacy.masking import list_maskings, list_profiles
from tunehive.studio.i18n import install_language
from tunehive.studio.main_window import MainWindow
from tunehive.studio.privacy import COLUMN_ACTION, COLUMN_FOUND, COLUMN_STYLE, PrivacyDialog

IDENTITY = LocalIdentity(user_id="u_local", display_name="Ayşe")
ROWS = [
    {"instruction": "Zeynep Ak (zeynep@firma.com) aradı.", "output": "Döndük: zeynep@firma.com"},
    {"instruction": "Destek: destek@firma.com", "output": "Tamam."},
    {"instruction": "TC 10000000146 kayıtlı.", "output": "Silinecek."},
]


@pytest.fixture(autouse=True)
def english(qapp: QApplication) -> None:
    install_language(qapp, "en")


@pytest.fixture
def window(qtbot: QtBot, tmp_path: Path) -> MainWindow:
    project = Project.init(tmp_path / "proj", name="Gizlilik", actor=IDENTITY.user_id)
    with project.event_log() as log:
        project.create_assistant("Destek", actor=IDENTITY.user_id, sink=log.record)
    settings = QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat)
    window = MainWindow(IDENTITY, settings, detect_hardware=False)
    qtbot.addWidget(window)
    window.open_project(project.root)
    qtbot.waitUntil(lambda: window.assistant_id is not None, timeout=10_000)
    return window


@pytest.fixture
def source(tmp_path: Path) -> Path:
    path = tmp_path / "talepler.jsonl"
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in ROWS), encoding="utf-8")
    return path


def open_dialog(qtbot: QtBot, window: MainWindow, source: Path) -> PrivacyDialog:
    window.check_personal_data(source)
    qtbot.waitUntil(
        lambda: any(isinstance(w, PrivacyDialog) for w in QApplication.topLevelWidgets()),
        timeout=10_000,
    )
    return next(w for w in QApplication.topLevelWidgets() if isinstance(w, PrivacyDialog))


def row_of(dialog: PrivacyDialog, detector: str) -> int:
    return dialog.detectors().index(detector)


def choose(dialog: PrivacyDialog, detector: str, action: str, style: str = "tag") -> None:
    row = row_of(dialog, detector)
    for column, value in ((COLUMN_ACTION, action), (COLUMN_STYLE, style)):
        box = dialog.table.cellWidget(row, column)
        assert isinstance(box, QComboBox)
        box.setCurrentIndex(box.findData(value))


def test_scan_choose_save_and_write_a_masked_copy(
    qtbot: QtBot, window: MainWindow, source: Path
) -> None:
    dialog = open_dialog(qtbot, window, source)
    dialog.words.setPlainText("Zeynep Ak")
    dialog.allow.setPlainText("destek@firma.com")
    dialog.start_scan()
    qtbot.waitUntil(lambda: dialog.report is not None, timeout=10_000)
    found = dialog.table.item(row_of(dialog, "email"), COLUMN_FOUND)
    assert found is not None
    assert found.text() == "2"
    assert "3 rows scanned: 4 values of 3 kinds found." in dialog.summary.text()
    dialog.table.setCurrentCell(row_of(dialog, "email"), 0)
    assert "[zeynep@firma.com]" in dialog.examples.toPlainText()
    assert "1 found values are on the never-mask list." in dialog.examples.toPlainText()

    dialog.write.click()
    assert "Everything is set to Keep" in dialog.status.text()

    choose(dialog, "email", "mask", "pseudonym")
    choose(dialog, "own_words", "mask")
    choose(dialog, "id_number", "remove_row")
    dialog.profile_name.setText("Destek talepleri")
    dialog.save.click()
    assert window.project is not None
    assert [p.name for p in list_profiles(window.project)] == ["Destek talepleri"]

    dialog.write.click()
    qtbot.waitUntil(lambda: "Wrote" in dialog.status.text(), timeout=10_000)
    masked = window.project.root / "data" / "talepler-masked.jsonl"
    rows = read_jsonl(masked)
    assert rows[0] == {"instruction": "[NAME] ([EMAIL_1]) aradı.", "output": "Döndük: [EMAIL_1]"}
    assert len(rows) == 2
    assert window.dataset_step.last_path == masked
    assert list_maskings(window.project)[0].removed_by == {"id_number": 1}
    dialog.close()


def test_the_documents_are_masked_from_the_next_indexing(
    qtbot: QtBot, window: MainWindow, tmp_path: Path
) -> None:
    from tunehive.core.knowledge.base import KnowledgeBase, knowledge_folder

    assert window.project is not None and window.assistant_id is not None
    base = KnowledgeBase(knowledge_folder(window.project.assistant_dir(window.assistant_id)))
    report = tmp_path / "rapor.txt"
    report.write_text("Hazırlayan: Zeynep Ak, zeynep@okul.edu.tr\n\nPeriyot 2,01 s.", "utf-8")
    base.add(report, IDENTITY.user_id)

    window.check_documents_personal_data()
    qtbot.waitUntil(
        lambda: any(isinstance(w, PrivacyDialog) for w in QApplication.topLevelWidgets()),
        timeout=10_000,
    )
    dialog = next(w for w in QApplication.topLevelWidgets() if isinstance(w, PrivacyDialog))
    assert dialog.for_documents
    assert not dialog.columns.isVisibleTo(dialog)
    assert not dialog.stop.isVisibleTo(dialog)
    dialog.words.setPlainText("Zeynep Ak")
    dialog.start_scan()
    qtbot.waitUntil(lambda: dialog.report is not None, timeout=10_000)
    assert "1 passages scanned: 2 values of 2 kinds found." in dialog.summary.text()
    dialog.table.setCurrentCell(row_of(dialog, "email"), 0)
    assert "rapor.txt, p. 1: …" in dialog.examples.toPlainText()

    choose(dialog, "email", "mask")
    choose(dialog, "own_words", "mask")
    dialog.profile_name.setText("Raporlar")
    dialog.write.click()
    assert "from the next indexing on" in dialog.status.text()
    masking = base.masking()
    assert masking is not None and masking.name == "Raporlar"
    assert dialog.stop.isVisibleTo(dialog)
    assert all("Zeynep" not in c.text for c in base.chunks())
    qtbot.waitUntil(lambda: window.knowledge_page.snapshot.masking is not None, timeout=10_000)
    assert "Personal data masked (Raporlar)" in window.knowledge_page.index_card.detail.text()

    dialog.stop.click()
    assert base.masking() is None
    dialog.close()

    again = open_documents_dialog(qtbot, window)
    assert again.words.toPlainText() == ""
    again.close()


def open_documents_dialog(qtbot: QtBot, window: MainWindow) -> PrivacyDialog:
    for widget in QApplication.topLevelWidgets():
        if isinstance(widget, PrivacyDialog):
            widget.close()
            widget.deleteLater()
    QApplication.processEvents()
    window.check_documents_personal_data()
    qtbot.waitUntil(
        lambda: any(
            isinstance(w, PrivacyDialog) and w.isVisible() for w in QApplication.topLevelWidgets()
        ),
        timeout=10_000,
    )
    return next(
        w for w in QApplication.topLevelWidgets() if isinstance(w, PrivacyDialog) and w.isVisible()
    )


def test_a_saved_profile_fills_the_dialog(qtbot: QtBot, window: MainWindow, source: Path) -> None:
    dialog = open_dialog(qtbot, window, source)
    dialog.pattern.setText("(")
    dialog.start_scan()
    assert "not a valid regular expression" in dialog.status.text()
    dialog.pattern.setText(r"\d{11}")
    choose(dialog, "own_pattern", "mask")
    dialog.profile_name.setText("Kimlik")
    dialog.save.click()
    dialog.close()

    again = open_dialog(qtbot, window, source)
    again.profile_choice.setCurrentIndex(again.profile_choice.findData("Kimlik"))
    assert again.pattern.text() == r"\d{11}"
    box = again.table.cellWidget(row_of(again, "own_pattern"), COLUMN_ACTION)
    assert isinstance(box, QComboBox)
    assert box.currentData() == "mask"
    again.close()
