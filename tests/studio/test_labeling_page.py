"""The labels step and the dataset analysis, from the main window.

A bag-of-words stand-in replaces the embedding model, so nothing is downloaded.
"""

import hashlib
import json
import re
from collections.abc import Sequence
from pathlib import Path

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication
from pytestqt.qtbot import QtBot

from tunehive.core.assistants.project import Project
from tunehive.core.datasets.loading import read_jsonl
from tunehive.core.evaluation import embeddings
from tunehive.core.identity import LocalIdentity
from tunehive.studio.analysis import AnalysisDialog
from tunehive.studio.i18n import install_language
from tunehive.studio.main_window import MainWindow

IDENTITY = LocalIdentity(user_id="u_local", display_name="Ayşe")
ROWS = [
    {"metin": "Kargo gecikti, paket gelmedi.", "etiket": "şikayet"},
    {"metin": "Ürün harika, çok memnunum.", "etiket": "övgü"},
    {"metin": "Paket hâlâ kargoda bekliyor.", "etiket": ""},
    {"metin": "Harika hizmet, memnunum.", "etiket": ""},
    {"metin": "Kargo yine gecikti.", "etiket": ""},
]


class WordEmbedder:
    def __init__(self, *_args: object, **_kwargs: object) -> None:
        self.model_id = embeddings.DEFAULT_SEMANTIC_MODEL.ref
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
def english(qapp: QApplication) -> None:
    install_language(qapp, "en")


@pytest.fixture
def window(qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> MainWindow:
    monkeypatch.setattr(embeddings, "TransformerEmbedder", WordEmbedder)
    project = Project.init(tmp_path / "proj", name="Etiket", actor=IDENTITY.user_id)
    with project.event_log() as log:
        project.create_assistant("Destek", actor=IDENTITY.user_id, sink=log.record)
    settings = QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat)
    window = MainWindow(IDENTITY, settings, detect_hardware=False)
    qtbot.addWidget(window)
    window.confirm = lambda title, question: True  # type: ignore[method-assign]
    window.open_project(project.root)
    qtbot.waitUntil(lambda: window.assistant_id is not None, timeout=10_000)
    return window


@pytest.fixture
def source(tmp_path: Path) -> Path:
    path = tmp_path / "yorumlar.jsonl"
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in ROWS), encoding="utf-8")
    return path


def start(qtbot: QtBot, window: MainWindow, source: Path) -> None:
    page = window.labeling_page

    def columns(
        path: Path, columns: list[str], text_column: str | None, label_column: str | None
    ) -> tuple[str, str | None]:
        return "metin", "etiket"

    page.ask_columns = columns  # type: ignore[method-assign]
    window.show_step("labels")
    qtbot.waitUntil(lambda: not page.empty.isHidden(), timeout=10_000)
    page.file_chosen.emit(source)
    qtbot.waitUntil(lambda: page.snapshot.record is not None, timeout=10_000)


def test_quick_labeling_with_keys_skip_and_undo(
    qtbot: QtBot, window: MainWindow, source: Path
) -> None:
    page = window.labeling_page
    start(qtbot, window, source)
    assert page.snapshot.counts == {"şikayet": 1, "övgü": 1}
    assert page.label_list.count() == 2
    page.show_mode(1)
    first = page.current_item()
    assert first is not None
    assert first.id == 2  # the first unlabeled text, in file order (no suggestions yet)
    assert page.quick_text.toPlainText() == first.text

    page._quick_label_number(1)  # "şikayet"
    qtbot.waitUntil(lambda: page.snapshot.counts.get("şikayet") == 2, timeout=10_000)
    following = page.current_item()
    assert following is not None
    assert following.id == 3
    page._skip()
    skipped_to = page.current_item()
    assert skipped_to is not None
    assert skipped_to.id == 4

    page._undo_last()  # takes back the label of item 2
    qtbot.waitUntil(lambda: page.snapshot.counts.get("şikayet") == 1, timeout=10_000)
    back = page.current_item()
    assert back is not None
    assert back.id == 2


def test_suggestions_table_label_set_and_use(
    qtbot: QtBot, window: MainWindow, source: Path
) -> None:
    page = window.labeling_page
    start(qtbot, window, source)
    page.suggest.click()
    qtbot.waitUntil(
        lambda: any(i.suggestion for i in page.snapshot.items if i.label is None), timeout=10_000
    )
    by_id = {item.id: item for item in page.snapshot.items}
    assert by_id[2].suggestion == "şikayet"
    assert by_id[3].suggestion == "övgü"

    page.filter.setCurrentIndex(page.filter.findData("__unlabeled"))
    page._fill_table()
    assert page.table.rowCount() == 3
    page.table.selectAll()
    page.accept_suggested.click()
    qtbot.waitUntil(lambda: all(i.label for i in page.snapshot.items), timeout=10_000)

    page.add_label_requested.emit("iade")
    qtbot.waitUntil(lambda: "iade" in page.snapshot.counts, timeout=10_000)
    page.rename_label_requested.emit("övgü", "olumlu")
    qtbot.waitUntil(lambda: "olumlu" in page.snapshot.counts, timeout=10_000)
    assert page.snapshot.counts["olumlu"] == 2

    page.export.click()
    qtbot.waitUntil(lambda: "Saved" in page.status.text(), timeout=10_000)
    assert window.project is not None
    train = next((window.project.root / "data").glob("*-labels-train.jsonl"))
    assert {row["output"] for row in read_jsonl(train)} <= {"şikayet", "olumlu"}
    assert window.dataset_step.last_path == train


def test_the_dataset_analysis_opens_from_the_dataset_step(
    qtbot: QtBot, window: MainWindow, source: Path
) -> None:
    window.analyze_dataset(source)
    qtbot.waitUntil(
        lambda: any(isinstance(w, AnalysisDialog) for w in QApplication.topLevelWidgets()),
        timeout=10_000,
    )
    dialog = next(w for w in QApplication.topLevelWidgets() if isinstance(w, AnalysisDialog))
    assert dialog.rows_card.value.text() == "5"
    assert dialog.kind_card.value.text() == "Texts with labels"
    assert "2 labeled, 3 without a label" in dialog.labels_summary.text()
    dialog.group_by_topic()
    qtbot.waitUntil(lambda: not dialog.topics_table.isHidden(), timeout=10_000)
    assert dialog.topics_table.rowCount() >= 2
    dialog.close()
