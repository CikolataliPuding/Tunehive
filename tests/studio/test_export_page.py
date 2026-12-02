"""Studio M4: the export step."""

import json
from collections.abc import Callable, Iterator, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication
from pytestqt.qtbot import QtBot

from tunehive.core.assistants.project import Project
from tunehive.core.assistants.versions import VersionRecord, create_version, evaluate_for_version
from tunehive.core.evaluation.evalset import EvalItem, EvalSet
from tunehive.core.evaluation.report import EvalSummary
from tunehive.core.identity import LocalIdentity
from tunehive.core.training.record import BaseModelRecord, DatasetRecord
from tunehive.core.training.runner import run_training
from tunehive.studio.export import ExportPage, free_folder
from tunehive.studio.i18n import install_language
from tunehive.studio.main_window import MainWindow

IDENTITY = LocalIdentity(user_id="u_test", display_name="Test User")


@pytest.fixture(autouse=True)
def english(qapp: QApplication) -> Iterator[None]:
    install_language(qapp, "en")
    yield


def version(number: int, license: str | None = "apache-2.0") -> VersionRecord:
    return VersionRecord(
        version_id=f"v{number}",
        number=number,
        assistant_id="support",
        run_id=f"r{number}",
        previous_version_id=f"v{number - 1}" if number > 1 else None,
        created_at=datetime.now(UTC),
        created_by="u_test",
        dataset=DatasetRecord(
            name="manual", format="chat", version_id="ds", template_id="chat-v1", num_rows=120
        ),
        split=None,
        base_model=BaseModelRecord(
            model_id="Qwen/Qwen2.5-0.5B-Instruct", source="hf", revision="abc", license=license
        ),
        method="qlora",
        adapter_sha256="0" * 64,
        validation_metrics={},
        eval_set_name="evals",
        eval_set_hash="sha256:x",
        eval_report_sha256="1" * 64,
        eval_summary=EvalSummary(
            compared_with="previous" if number > 1 else "base",
            improved=2,
            regressed=1,
            unchanged=5,
            variants={},
        ),
    )


def same_answers(
    resolved: Any,
    method: Any,
    dataset_format: Any,
    device_preference: str,
    adapters: Mapping[str, Path],
    items: Sequence[EvalItem],
    settings: Any,
    cancel_requested: Callable[[], bool] = lambda: False,
) -> dict[str, list[str]]:
    return {name: ["A"] * len(items) for name in ["base", *adapters]}


def test_free_folder_skips_folders_in_use(tmp_path: Path) -> None:
    assert free_folder(tmp_path, "a-v1-merged") == tmp_path / "a-v1-merged"
    (tmp_path / "a-v1-merged").mkdir()
    assert free_folder(tmp_path, "a-v1-merged") == tmp_path / "a-v1-merged"  # empty is fine
    (tmp_path / "a-v1-merged" / "x").write_text("", encoding="utf-8")
    (tmp_path / "a-v1-merged-2").mkdir()
    (tmp_path / "a-v1-merged-2" / "x").write_text("", encoding="utf-8")
    assert free_folder(tmp_path, "a-v1-merged") == tmp_path / "a-v1-merged-3"


def test_export_page_offers_versions_newest_first(qtbot: QtBot, tmp_path: Path) -> None:
    page = ExportPage()
    qtbot.addWidget(page)
    assert page.no_versions.isVisibleTo(page) and not page.content.isVisibleTo(page)

    page.set_versions(tmp_path, "support", [version(1), version(2, license=None)])
    assert page.content.isVisibleTo(page)
    assert page.version_id() == "v2"
    assert page.base_model.detail.text() == "License unknown"
    assert "license is unknown" in page.license_note.text()
    assert page.evaluation.value.text() == "2 improved, 1 regressed"
    assert page.target_dir() == tmp_path / "exports" / "support-v2-merged"
    assert page.dtype_holder.isVisibleTo(page)

    page.adapter.setChecked(True)
    assert page.target_dir() == tmp_path / "exports" / "support-v2-adapter"
    assert not page.dtype_holder.isVisibleTo(page)
    page.select_version("v1")
    assert "apache-2.0" in page.license_note.text()

    with qtbot.waitSignal(page.export_requested) as requested:
        page.export.click()
    assert requested.args == [
        "v1",
        tmp_path / "exports" / "support-v1-adapter",
        "adapter",
        "bfloat16",
    ]


@pytest.mark.slow
def test_export_from_studio(qtbot: QtBot, tmp_path: Path, tiny_model_dir: Path) -> None:
    dataset = tmp_path / "data.jsonl"
    dataset.write_text(
        "\n".join(
            json.dumps({"instruction": f"Question {i}?", "output": f"Answer {i}."})
            for i in range(12)
        ),
        encoding="utf-8",
    )
    project = Project.init(tmp_path / "proj", name="test", actor=IDENTITY.user_id)
    with project.event_log() as log:
        project.create_assistant("Support", actor=IDENTITY.user_id, sink=log.record)
        config = project.prepare_run(
            {
                "model": {"source": "local", "ref": str(tiny_model_dir)},
                "dataset_path": str(dataset),
                "device": "cpu",
                "lora": {"r": 4, "alpha": 8, "target_modules": ["c_attn"]},
                "max_steps": 1,
                "batch_size": 4,
                "max_length": 64,
                "run_id": "r1",
            },
            assistant_id="support",
            actor=IDENTITY.user_id,
            recipe_dir=tmp_path,
        )
        run_training(config, log.record)
        evaluate_for_version(
            project,
            "support",
            "r1",
            EvalSet(name="e", items=[EvalItem(prompt="Q?", reference="A", check="exact")]),
            actor=IDENTITY.user_id,
            sink=log.record,
            generate=same_answers,
        )
        create_version(project, "support", "r1", actor=IDENTITY.user_id, sink=log.record)

    settings = QSettings(str(tmp_path / "studio.ini"), QSettings.Format.IniFormat)
    window = MainWindow(IDENTITY, settings, detect_hardware=False)
    qtbot.addWidget(window)
    page = window.export_page
    try:
        window.open_project(project.root)
        qtbot.waitUntil(lambda: page.version_id() == "v1", timeout=10_000)
        window.show_step("export")
        page.merged.setChecked(True)
        page.dtype.setCurrentIndex(page.dtype.findData("float32"))
        target = page.target_dir()
        assert target == project.root / "exports" / "support-v1-merged"

        page.export.click()
        assert window.exporting is not None and window.busy_message() is not None
        qtbot.waitUntil(lambda: window.exporting is None, timeout=300_000)
        assert "Export finished." in page.status.text(), page.status.text()
        qtbot.waitUntil(lambda: page.result.isVisibleTo(page), timeout=10_000)
        assert page.result_path.text() == "exports/support-v1-merged"
        assert page.result_detail.text().startswith("merged model of v1")
        assert (target / "tunehive_export.json").is_file()
        # The folder is taken now; the next export gets a new one.
        assert page.target_dir() == project.root / "exports" / "support-v1-merged-2"
    finally:
        window.stop_jobs(timeout_seconds=30)
