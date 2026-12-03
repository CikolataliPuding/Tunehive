"""The documents step: add, index, try a question and remove, from the main window."""

import hashlib
import re
from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication
from pytestqt.qtbot import QtBot

from tunehive.core.assistants.project import Project
from tunehive.core.evaluation import embeddings
from tunehive.core.identity import LocalIdentity
from tunehive.studio.i18n import install_language
from tunehive.studio.main_window import MainWindow

IDENTITY = LocalIdentity(user_id="u_local", display_name="Ayşe")


class WordEmbedder:
    def __init__(self, *_args: object, **_kwargs: object) -> None:
        self.model_id = "test/words"
        self.revision = "r1"

    def __call__(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            vector = [0.0] * 32
            for word in re.findall(r"\w+", text.casefold()):
                vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % 32] += 1.0
            vectors.append(vector)
        return vectors


@pytest.fixture(autouse=True)
def english(qapp: QApplication) -> Iterator[None]:
    install_language(qapp, "en")
    yield


@pytest.fixture
def window(qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> MainWindow:
    monkeypatch.setattr(embeddings, "TransformerEmbedder", WordEmbedder)
    project = Project.init(tmp_path / "proj", name="Bakım", actor=IDENTITY.user_id)
    with project.event_log() as log:
        project.create_assistant("Bakım asistanı", actor=IDENTITY.user_id, sink=log.record)
    settings = QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat)
    window = MainWindow(IDENTITY, settings, detect_hardware=False)
    qtbot.addWidget(window)
    window.confirm = lambda title, question: True  # type: ignore[method-assign]
    window.open_project(project.root)
    qtbot.waitUntil(lambda: window.assistant_id is not None, timeout=10_000)
    return window


def test_documents_from_adding_to_searching(
    qtbot: QtBot, window: MainWindow, tmp_path: Path
) -> None:
    page = window.knowledge_page
    window.show_step("knowledge")
    assert not page.empty.isHidden() and page.content.isHidden()

    manual = tmp_path / "kilavuz.txt"
    manual.write_text(
        "Yağ filtresi 2000 saatte değiştirilir.\n\nEmniyet valfi ayda bir test edilir.",
        encoding="utf-8",
    )
    broken = tmp_path / "taranmis.xlsx"
    broken.write_bytes(b"x")
    page.add_requested.emit([manual, broken])
    qtbot.waitUntil(lambda: len(page.snapshot.documents) == 1, timeout=10_000)
    assert "taranmis.xlsx" in page.status.text() or ".xlsx" in page.status.text()
    assert page.snapshot.state == "none"
    assert page.index.isEnabled() and not page.search.isEnabled()
    assert page.index_card.value.text() == "Not built"

    page.index.click()
    qtbot.waitUntil(lambda: page.snapshot.state == "current", timeout=30_000)
    assert "Indexed 1 documents" in page.status.text()
    assert not page.index.isEnabled()  # nothing to do until the documents change
    assert page.index_card.detail.text().startswith("Knowledge version ")

    page.query.setText("emniyet valfi ne zaman test edilir")
    page.search.click()
    qtbot.waitUntil(lambda: not page.results.isHidden(), timeout=10_000)
    document, passage = page.results.item(0, 1), page.results.item(0, 4)
    assert document is not None and passage is not None
    assert document.text() == "kilavuz.txt"
    assert "Emniyet valfi" in passage.text()

    page.table.selectRow(0)
    page.remove.click()
    qtbot.waitUntil(lambda: not page.snapshot.documents, timeout=10_000)
    assert not page.empty.isHidden()
