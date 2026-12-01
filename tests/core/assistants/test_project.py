import json
from pathlib import Path
from typing import Any

import pytest

from tunehive.core.assistants.project import Project, slugify
from tunehive.core.errors import TunehiveError
from tunehive.core.identity import load_or_create_identity, set_display_name
from tunehive.core.training.runner import run_training
from tunehive.protocol.events import AssistantCreated, Event

ACTOR = "u_test"


@pytest.fixture
def project(tmp_path: Path) -> Project:
    return Project.init(tmp_path / "proj", name="Bakım projesi", actor=ACTOR)


def recipe(tiny_model_dir: Path, dataset: Path, **overrides: Any) -> dict[str, Any]:
    values: dict[str, Any] = {
        "model": {"source": "local", "ref": str(tiny_model_dir)},
        "dataset_path": str(dataset),
        "device": "cpu",
        "lora": {"r": 4, "alpha": 8, "target_modules": ["c_attn"]},
        "max_steps": 2,
        "batch_size": 4,
        "max_length": 64,
        "progress_interval_seconds": 0,
    }
    values.update(overrides)
    return values


# --- project --------------------------------------------------------------------------


def test_init_writes_project_file_and_event_log(project: Project) -> None:
    data = json.loads((project.root / "tunehive.json").read_text(encoding="utf-8"))
    assert data["name"] == "Bakım projesi"
    assert data["created_by"] == ACTOR
    assert data["project_id"].startswith("p_")
    assert project.event_log_path.is_file()


def test_init_twice_is_refused(project: Project) -> None:
    with pytest.raises(TunehiveError) as info:
        Project.init(project.root, name="again", actor=ACTOR)
    assert info.value.key == "project.already_exists"


def test_open_finds_project_from_a_subfolder(project: Project) -> None:
    sub = project.root / "data" / "raw"
    sub.mkdir(parents=True)
    assert Project.open(sub).root == project.root


def test_open_outside_a_project(tmp_path: Path) -> None:
    with pytest.raises(TunehiveError, match="tunehive init"):
        Project.open(tmp_path)


# --- assistants -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "slug"),
    [
        ("Bakım El Kitabı Asistanı", "bakim-el-kitabi-asistani"),
        ("İş Güvenliği / SOC", "is-guvenligi-soc"),
        ("  ", "assistant"),
        ("Çok" * 40, ("cok" * 40)[:64]),
    ],
)
def test_slugify(name: str, slug: str) -> None:
    assert slugify(name) == slug


def test_create_assistant_emits_event_and_is_listed(project: Project) -> None:
    events: list[Event] = []
    assistant = project.create_assistant("Bakım asistanı", actor=ACTOR, sink=events.append)

    assert assistant.assistant_id == "bakim-asistani"
    assert project.get_assistant("bakim-asistani") == assistant
    assert project.list_assistants() == [assistant]
    (event,) = events
    assert isinstance(event, AssistantCreated)
    assert (event.actor, event.assistant_id, event.payload.name) == (
        ACTOR,
        "bakim-asistani",
        "Bakım asistanı",
    )


def test_same_name_gets_a_unique_id(project: Project) -> None:
    first = project.create_assistant("Support", actor=ACTOR, sink=lambda e: None)
    second = project.create_assistant("Support", actor=ACTOR, sink=lambda e: None)
    assert (first.assistant_id, second.assistant_id) == ("support", "support-2")


def test_explicit_id_must_be_free(project: Project) -> None:
    project.create_assistant("Support", actor=ACTOR, sink=lambda e: None, assistant_id="sup")
    with pytest.raises(TunehiveError) as info:
        project.create_assistant("Other", actor=ACTOR, sink=lambda e: None, assistant_id="sup")
    assert info.value.key == "assistant.already_exists"


def test_unknown_assistant(project: Project) -> None:
    with pytest.raises(TunehiveError, match="no assistant 'nope'"):
        project.get_assistant("nope")


# --- runs -----------------------------------------------------------------------------


def test_prepare_run_fills_project_fields_and_resolves_paths(
    project: Project, tiny_model_dir: Path, instructions_jsonl: Path
) -> None:
    project.create_assistant("Support", actor=ACTOR, sink=lambda e: None)
    recipe_dir = instructions_jsonl.parent
    config = project.prepare_run(
        recipe(tiny_model_dir, Path(instructions_jsonl.name)),
        assistant_id="support",
        actor=ACTOR,
        recipe_dir=recipe_dir,
    )
    assert (config.assistant_id, config.actor) == ("support", ACTOR)
    assert config.output_dir == project.runs_dir("support") / config.run_id
    assert config.dataset_path == instructions_jsonl.resolve()


@pytest.mark.parametrize(
    ("override", "key"),
    [
        ({"output_dir": "somewhere"}, "run.managed_field"),
        ({"assistant_id": "other"}, "run.assistant_mismatch"),
    ],
)
def test_prepare_run_rejects_project_managed_fields(
    project: Project, tiny_model_dir: Path, instructions_jsonl: Path, override: Any, key: str
) -> None:
    project.create_assistant("Support", actor=ACTOR, sink=lambda e: None)
    with pytest.raises(TunehiveError) as info:
        project.prepare_run(
            recipe(tiny_model_dir, instructions_jsonl, **override),
            assistant_id="support",
            actor=ACTOR,
            recipe_dir=Path("."),
        )
    assert info.value.key == key


def test_prepare_run_needs_an_existing_assistant(
    project: Project, tiny_model_dir: Path, instructions_jsonl: Path
) -> None:
    with pytest.raises(TunehiveError) as info:
        project.prepare_run(
            recipe(tiny_model_dir, instructions_jsonl), "nope", ACTOR, recipe_dir=Path(".")
        )
    assert info.value.key == "assistant.not_found"


def test_finished_run_is_listed_under_its_assistant(
    project: Project, tiny_model_dir: Path, instructions_jsonl: Path
) -> None:
    project.create_assistant("Support", actor=ACTOR, sink=lambda e: None)
    config = project.prepare_run(
        recipe(tiny_model_dir, instructions_jsonl, run_id="r1"),
        assistant_id="support",
        actor=ACTOR,
        recipe_dir=Path("."),
    )
    config.output_dir.mkdir(parents=True)
    (config.output_dir / "config.json").write_text(config.model_dump_json(), encoding="utf-8")
    with project.event_log() as log:

        def store(event: Event) -> None:
            log.append(event)

        run_training(config, store)

    (run,) = project.list_runs("support")
    assert (run.run_id, run.status, run.method) == ("r1", "finished", "lora")
    assert (run.completed_steps, run.total_steps) == (2, 2)
    assert run.base_model == f"local/{tiny_model_dir.name}"

    with pytest.raises(TunehiveError) as info:
        project.prepare_run(
            recipe(tiny_model_dir, instructions_jsonl, run_id="r1"),
            assistant_id="support",
            actor=ACTOR,
            recipe_dir=Path("."),
        )
    assert info.value.key == "run.already_exists"


def test_run_without_record_takes_status_from_events(
    project: Project, tiny_model_dir: Path, tmp_path: Path
) -> None:
    project.create_assistant("Support", actor=ACTOR, sink=lambda e: None)
    config = project.prepare_run(
        recipe(tiny_model_dir, tmp_path / "missing.jsonl", run_id="r2"),
        assistant_id="support",
        actor=ACTOR,
        recipe_dir=Path("."),
    )
    config.output_dir.mkdir(parents=True)
    (config.output_dir / "config.json").write_text(config.model_dump_json(), encoding="utf-8")
    from tunehive.protocol.events import TrainingFailed, TrainingFailedPayload

    with project.event_log() as log:
        log.append(
            TrainingFailed(
                actor=ACTOR,
                assistant_id="support",
                run_id="r2",
                payload=TrainingFailedPayload(error_code="dataset.file_not_found"),
            )
        )
    (run,) = project.list_runs("support")
    assert run.status == "failed"
    assert run.final_loss is None


# --- identity -------------------------------------------------------------------------


def test_identity_is_created_once_and_name_can_change(isolated_home: Path) -> None:
    first = load_or_create_identity()
    assert first.user_id.startswith("u_")
    assert load_or_create_identity() == first
    renamed = set_display_name("Ayşe")
    assert (renamed.user_id, renamed.display_name) == (first.user_id, "Ayşe")
    assert (isolated_home / "identity.json").is_file()
