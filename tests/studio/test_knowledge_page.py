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


def test_logs_show_as_logs_and_their_passages_cite_lines(
    qtbot: QtBot, window: MainWindow, tmp_path: Path
) -> None:
    page = window.knowledge_page
    window.show_step("knowledge")
    log = tmp_path / "auth.log.1"
    log.write_bytes(
        b"2026-12-05T09:00:01Z INFO sshd: session opened for user deploy\r\n"
        b"2026-12-05T09:01:12Z \x1b[31mWARN\x1b[0m sshd: Failed password for root\r\n"
    )
    page.add_requested.emit([log])
    qtbot.waitUntil(lambda: len(page.snapshot.documents) == 1, timeout=10_000)
    kind = page.table.item(0, 1)
    assert kind is not None
    assert kind.text() == "Log"

    page.index.click()
    qtbot.waitUntil(lambda: page.snapshot.state == "current", timeout=30_000)
    page.query.setText("failed password for root")
    page.search.click()
    qtbot.waitUntil(lambda: not page.results.isHidden(), timeout=10_000)
    where, passage = page.results.item(0, 2), page.results.item(0, 4)
    assert where is not None
    assert passage is not None
    assert where.text() == "lines 1-2"
    assert "Failed password" in passage.text()


def _drawn_pdf(pages: int) -> bytes:
    """A PDF whose pages have a drawing but no text, like scanned pages."""
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>", b""]
    kids = []
    for _ in range(pages):
        stream = b"10 10 m 200 150 l S"
        objects.append(b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream))
        objects.append(
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents %d 0 R >>"
            % len(objects)
        )
        kids.append(f"{len(objects)} 0 R")
    objects[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {pages} >>".encode()
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (number, obj)
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        xref,
    )
    return bytes(out)


class PageReader:
    description = "fake 1.0"
    languages = "tur+eng"

    def read_image(self, pgm: bytes) -> str:
        return "Taranmış sayfa: kompresör yağı her ay kontrol edilir."


def test_scanned_pdfs_are_read_with_ocr_and_show_progress(
    qtbot: QtBot, window: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tunehive.core.knowledge import ocr

    page = window.knowledge_page
    window.show_step("knowledge")
    scanned = tmp_path / "taranmis.pdf"
    scanned.write_bytes(_drawn_pdf(3))

    # Without Tesseract: a plain message on how to install it, nothing added.
    monkeypatch.setattr(ocr, "default_engine", lambda: None)
    page.add_requested.emit([scanned])
    qtbot.waitUntil(lambda: "Tesseract" in page.status.text(), timeout=10_000)
    assert "taranmis.pdf" in page.status.text()
    assert not page.snapshot.documents
    assert page.progress.isHidden()

    # With it: progress per page, then the document marked as scanned.
    updates: list[tuple[str, int, int]] = []
    show = page.show_reading_progress

    def record(name: str, done: int, total: int) -> None:
        updates.append((name, done, total))
        show(name, done, total)

    monkeypatch.setattr(page, "show_reading_progress", record)
    monkeypatch.setattr(ocr, "default_engine", PageReader)
    page.add_requested.emit([scanned])
    qtbot.waitUntil(lambda: len(page.snapshot.documents) == 1, timeout=10_000)
    assert updates == [("taranmis.pdf", 1, 3), ("taranmis.pdf", 2, 3), ("taranmis.pdf", 3, 3)]
    entry = page.snapshot.documents[0]
    assert entry.ocr is not None
    assert entry.ocr.pages == [1, 2, 3]
    kind = page.table.item(0, 1)
    assert kind is not None
    assert kind.text() == "Scanned PDF"
    assert "fake 1.0" in kind.toolTip()
