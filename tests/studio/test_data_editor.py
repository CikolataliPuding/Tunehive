"""Reviewing and fixing a dataset in Studio, including answers rated 👎 in Chat."""

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication
from pytestqt.qtbot import QtBot

from tunehive.core.assistants.project import Project
from tunehive.core.datasets.editing import read_edit_record
from tunehive.core.datasets.loading import read_rows
from tunehive.core.identity import LocalIdentity
from tunehive.core.sync import client as client_module
from tunehive.core.sync.connection import HubConnection
from tunehive.hub.app import create_app
from tunehive.hub.files import FileStore
from tunehive.hub.serving import ChatStore
from tunehive.hub.store import HubStore
from tunehive.protocol.serving import ChatMessage
from tunehive.studio.i18n import install_language
from tunehive.studio.main_window import MainWindow

IDENTITY = LocalIdentity(user_id="u_local", display_name="Ayşe")
URL = "http://hub.test:8765"
ROWS = [
    {"instruction": "Basınç kaç bar?", "output": "En fazla 10 bar."},
    {"instruction": "basınç kaç bar?", "output": "10 bar."},
    {"instruction": "Yağ filtresi ne zaman değişir?", "output": ""},
]


@pytest.fixture(autouse=True)
def english(qapp: QApplication) -> Iterator[None]:
    install_language(qapp, "en")
    yield


@pytest.fixture
def hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[HubStore]:
    store = HubStore(":memory:")
    app = create_app(store, files=FileStore(tmp_path / "files"))
    monkeypatch.setattr(
        client_module, "open_http", lambda url, timeout: TestClient(app, base_url=url)
    )
    yield store
    store.close()


def test_fix_a_broken_dataset_and_add_chat_feedback(
    qtbot: QtBot, tmp_path: Path, hub: HubStore
) -> None:
    builder = hub.create_user("Ayşe", role="builder")
    member = hub.create_user("Mehmet", role="member")
    project = Project.init(tmp_path / "proj", name="Bakım", actor=IDENTITY.user_id)
    with project.event_log() as log:
        assistant = project.create_assistant("Bakım", actor=IDENTITY.user_id, sink=log.record)
    # Mehmet asked the published assistant something and rated the answer 👎.
    chats = ChatStore(hub)
    from datetime import UTC, datetime

    mehmet = hub.get_user(member.user_id)
    assert mehmet is not None
    completion = chats.record_answer(
        mehmet,
        assistant.assistant_id,
        "v1",
        [ChatMessage(role="user", content="Emniyet valfi ne sıklıkla test edilir?")],
        "Bilmiyorum.",
        datetime.now(UTC),
    )
    chats.rate(mehmet, completion, "down", "Ayda bir olmalı.", datetime.now(UTC))

    data = tmp_path / "bakim.jsonl"
    data.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in ROWS), encoding="utf-8")
    settings = QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat)
    window = MainWindow(IDENTITY, settings, detect_hardware=False)
    qtbot.addWidget(window)
    window.confirm = lambda title, question: True  # type: ignore[method-assign]
    window.sync.set_connection(HubConnection(url=URL, token=builder.token))
    window.open_project(project.root)
    qtbot.waitUntil(lambda: window.sync.role == "builder", timeout=10_000)

    step = window.dataset_step
    step.load(data)
    qtbot.waitUntil(lambda: "Review and fix" in step.status.text(), timeout=10_000)
    assert not step.review.isHidden()  # the broken file can still be opened to fix it

    step.review.click()
    page = window.editor_page
    qtbot.waitUntil(lambda: window.pages.currentWidget() is page, timeout=10_000)
    assert str(page.filter.currentData()) == "problems"
    assert page.table.rowCount() == 3
    assert page.problems_card.value.text() == "3"
    assert not page.from_feedback.isHidden()

    page.remove_duplicates.click()
    assert "1 repeated questions removed" in page.status.text()
    page.table.selectRow(page.visible_ids.index(2))
    key, answer = page.editors[2]
    assert key == "output"
    answer.setPlainText("2000 çalışma saatinde bir.")
    page.apply.click()
    assert page.editor is not None
    assert page.editor.issues() == {}, (page.editor.issues(), [r.data for r in page.editor.rows])

    page.from_feedback.click()
    qtbot.waitUntil(lambda: "were added as rows to fix" in page.status.text(), timeout=10_000)
    assert str(page.filter.currentData()) == "needs_fix"
    feedback_row = page.visible_ids[0]
    page.table.selectRow(0)
    assert "Ayda bir olmalı." in page.hint.text()
    page.editors[2][1].setPlainText("Emniyet valfi ayda bir test edilir.")
    page.apply.click()
    assert "needs_fix" not in page.editor.get(feedback_row).labels

    target = tmp_path / "bakim-edited.jsonl"
    page.save_requested.emit(target)
    qtbot.waitUntil(lambda: window.draft.dataset_path == target, timeout=10_000)
    assert data.read_text(encoding="utf-8").count("\n") == 2  # the original is unchanged
    saved = read_rows(target)
    assert [r["output"] for r in saved] == [
        "En fazla 10 bar.",
        "2000 çalışma saatinde bir.",
        "Emniyet valfi ayda bir test edilir.",
    ]
    record = read_edit_record(target)
    assert record is not None
    assert (record.changed, record.added, record.removed, record.from_feedback) == (1, 1, 1, 1)
    preview = window.draft.preview
    assert preview is not None and preview.num_rows == 3
    window.sync.stop()
