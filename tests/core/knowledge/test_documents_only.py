"""Documents-only versions: a base model without training that answers from documents.

The documents are indexed with a bag-of-words stand-in for the embedding model and the
tiny local test model plays the base model, so nothing is downloaded.
"""

import hashlib
import json
import re
import shutil
import zipfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from tunehive.core.assistants.project import Project
from tunehive.core.assistants.versions import (
    KNOWLEDGE_COPY,
    VERSION_FILE,
    VersionRecord,
    create_documents_version,
    create_version,
    documents_eval_dir,
    evaluate_documents_only,
    evaluate_for_version,
    get_version,
    list_versions,
    versions_dir,
)
from tunehive.core.errors import TunehiveError
from tunehive.core.evaluation.evalset import EvalItem, EvalSet, load_eval_set
from tunehive.core.evaluation.generation import GenerationSettings
from tunehive.core.evaluation.process import EvaluationJob
from tunehive.core.knowledge.base import KnowledgeBase, VectorIndex, knowledge_folder
from tunehive.core.knowledge.retrieval import Retriever
from tunehive.core.models.sources import ModelRef, ResolvedModel
from tunehive.protocol.events import Event, VersionCreated

ACTOR = "u_test"
MANUAL = (
    "Yağ filtresi 2000 çalışma saatinde bir değiştirilir.\n\n"
    "Emniyet valfi ayda bir test edilir; basınç 10 bar'ı geçmemelidir.\n\n"
    "Hava filtresi her 500 saatte temizlenir."
)
NOT_FOUND = "Belgelerde bulamadım."


def words(texts: Sequence[str]) -> list[list[float]]:
    vectors = []
    for text in texts:
        vector = [0.0] * 64
        for word in re.findall(r"\w+", text.casefold()):
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % 64] += 1.0
        vectors.append(vector)
    return vectors


class Plain:
    """A stand-in for base-model generation that remembers what it was asked."""

    def __init__(self) -> None:
        self.sets: dict[str, list[EvalItem]] = {}
        self.resolved: ResolvedModel | None = None

    def __call__(
        self,
        resolved: ResolvedModel,
        device_preference: str,
        item_sets: Mapping[str, Sequence[EvalItem]],
        settings: GenerationSettings,
        cancel_requested: Callable[[], bool] = lambda: False,
    ) -> dict[str, list[str]]:
        self.resolved = resolved
        self.sets = {name: list(items) for name, items in item_sets.items()}
        # Without the documents the model guesses; with them it finds "10 bar".
        return {
            name: ["10 bar" if name == "candidate" else "bilmiyorum"] * len(items)
            for name, items in item_sets.items()
        }


@pytest.fixture
def project(tmp_path: Path) -> Project:
    project = Project.init(tmp_path / "proj", name="test", actor=ACTOR)
    project.create_assistant("Bakım", actor=ACTOR, sink=lambda e: None)
    return project


def index_documents(project: Project, tmp_path: Path, extra: str | None = None) -> KnowledgeBase:
    manual = tmp_path / "kilavuz.txt"
    manual.write_text(MANUAL, encoding="utf-8")
    base = KnowledgeBase(knowledge_folder(project.assistant_dir("bakim")))
    base.add(manual, ACTOR)
    if extra is not None:
        more = tmp_path / "ek.txt"
        more.write_text(extra, encoding="utf-8")
        base.add(more, ACTOR)
    base.build_index(words, "test/words", "r1", min_score=0.2, not_found_answer=NOT_FOUND)
    return base


def retriever_for(base: KnowledgeBase) -> Retriever:
    return Retriever(base.open_index(), words)


def evals(tmp_path: Path) -> EvalSet:
    path = tmp_path / "evals.jsonl"
    rows = [
        {
            "prompt": "Emniyet valfi basıncı en fazla kaç bar?",
            "check": "contains",
            "keywords": ["10"],
        },
        {"prompt": "Uzay gemisi", "check": "contains", "keywords": ["bulamadım"]},
    ]
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    return load_eval_set(path)


def local_model(tiny_model_dir: Path) -> ModelRef:
    return ModelRef(source="local", ref=str(tiny_model_dir))


def evaluate(
    project: Project, tmp_path: Path, tiny_model_dir: Path, base: KnowledgeBase, sink: Any = None
) -> Plain:
    plain = Plain()
    evaluate_documents_only(
        project,
        "bakim",
        local_model(tiny_model_dir),
        evals(tmp_path),
        actor=ACTOR,
        sink=sink or (lambda e: None),
        generate=plain,
        retriever=retriever_for(base),
    )
    return plain


def test_the_base_model_is_evaluated_with_and_without_the_documents(
    project: Project, tmp_path: Path, tiny_model_dir: Path
) -> None:
    base = index_documents(project, tmp_path)
    events: list[Event] = []
    plain = evaluate(project, tmp_path, tiny_model_dir, base, events.append)

    # Without documents: every question as asked. With them: only covered questions,
    # each with its passages; "Uzay gemisi" is answered "not found" without the model.
    assert [item.input for item in plain.sets["base"]] == ["", ""]
    assert [item.prompt for item in plain.sets["candidate"]] == [
        "Emniyet valfi basıncı en fazla kaç bar?"
    ]
    assert "10 bar" in plain.sets["candidate"][0].input
    assert plain.resolved is not None
    assert plain.resolved.model_id == "local/tiny-gpt2"

    report_file = documents_eval_dir(project, "bakim") / "eval_report.json"
    report = json.loads(report_file.read_text(encoding="utf-8"))
    assert report["run_id"] is None
    assert report["report_version"] == 2
    assert report["base_model"] == {
        "model_id": "local/tiny-gpt2",
        "source": "local",
        "revision": None,
        "license": "mit",
    }
    assert report["summary"]["compared_with"] == "base"
    assert report["summary"]["improved"] == 2  # the documents answer both questions
    space = report["items"][1]["results"]
    assert (space["base"]["answer"], space["candidate"]["answer"]) == ("bilmiyorum", NOT_FOUND)
    assert [e.type for e in events] == ["evaluation.done"]
    assert events[0].run_id is None


def test_a_documents_only_version_needs_no_run(
    project: Project, tmp_path: Path, tiny_model_dir: Path
) -> None:
    base = index_documents(project, tmp_path)
    evaluate(project, tmp_path, tiny_model_dir, base)
    events: list[Event] = []
    version = create_documents_version(project, "bakim", actor=ACTOR, sink=events.append)

    assert (version.kind, version.format_version, version.version_id) == ("documents", 2, "v1")
    assert (version.run_id, version.dataset, version.adapter_sha256, version.method) == (
        None,
        None,
        None,
        None,
    )
    assert version.base_model.model_id == "local/tiny-gpt2"
    assert version.base_model.license == "mit"
    assert version.knowledge is not None
    assert version.knowledge.documents == 1
    assert version.prompt_format == "chat"
    assert "transformers" in version.library_versions
    folder = versions_dir(project, "bakim") / "v1"
    assert sorted(p.name for p in (folder / KNOWLEDGE_COPY).iterdir()) == [
        "chunks.jsonl",
        "index.json",
        "vectors.safetensors",
    ]
    report = (folder / "eval_report.json").read_bytes()
    assert hashlib.sha256(report).hexdigest() == version.eval_report_sha256
    assert get_version(project, "bakim", "v1") == version

    (event,) = events
    assert isinstance(event, VersionCreated)
    assert (event.run_id, event.payload.kind, event.payload.dataset_version_id) == (
        None,
        "documents",
        None,
    )
    assert event.payload.knowledge_version_id == version.knowledge.knowledge_version_id
    # Metadata only: no questions, answers or file paths.
    assert "Emniyet" not in event.model_dump_json()
    assert "proj" not in event.model_dump_json()

    with pytest.raises(TunehiveError) as again:
        create_documents_version(project, "bakim", actor=ACTOR, sink=lambda e: None)
    assert again.value.key == "version.evaluation_already_versioned"


def test_changed_documents_need_a_new_evaluation(
    project: Project, tmp_path: Path, tiny_model_dir: Path
) -> None:
    base = index_documents(project, tmp_path)
    evaluate(project, tmp_path, tiny_model_dir, base)
    index_documents(project, tmp_path, extra="Kayış gerginliği haftada bir kontrol edilir.")
    with pytest.raises(TunehiveError) as info:
        create_documents_version(project, "bakim", actor=ACTOR, sink=lambda e: None)
    assert info.value.key == "version.knowledge_changed"
    assert list_versions(project, "bakim") == []


def test_documents_only_needs_documents_and_an_evaluation(
    project: Project, tmp_path: Path, tiny_model_dir: Path
) -> None:
    model, eval_set, plain = local_model(tiny_model_dir), evals(tmp_path), Plain()
    with pytest.raises(TunehiveError) as no_documents:
        evaluate_documents_only(
            project, "bakim", model, eval_set, actor=ACTOR, sink=lambda e: None, generate=plain
        )
    assert no_documents.value.key == "knowledge.no_documents"
    with pytest.raises(TunehiveError) as no_evaluation:
        create_documents_version(project, "bakim", actor=ACTOR, sink=lambda e: None)
    assert no_evaluation.value.key == "version.no_documents_evaluation"


def test_the_base_model_answers_for_real(
    project: Project, tmp_path: Path, tiny_model_dir: Path
) -> None:
    """The default generation path: the tiny model, no adapter, its chat template."""
    base = index_documents(project, tmp_path)
    report = evaluate_documents_only(
        project,
        "bakim",
        local_model(tiny_model_dir),
        evals(tmp_path),
        actor=ACTOR,
        sink=lambda e: None,
        device="cpu",
        settings=GenerationSettings(max_new_tokens=3, batch_size=2),
        retriever=retriever_for(base),
    )
    assert set(report.items[0].results) == {"base", "candidate"}
    assert report.items[1].results["candidate"].answer == NOT_FOUND


def test_a_base_model_without_a_chat_template_is_refused(
    project: Project, tmp_path: Path, tiny_model_dir: Path
) -> None:
    plain_model = tmp_path / "no-chat"
    shutil.copytree(tiny_model_dir, plain_model)
    config = plain_model / "tokenizer_config.json"
    data = json.loads(config.read_text(encoding="utf-8"))
    data.pop("chat_template", None)
    config.write_text(json.dumps(data), encoding="utf-8")
    (plain_model / "chat_template.jinja").unlink(missing_ok=True)
    retriever = retriever_for(index_documents(project, tmp_path))
    model, eval_set = ModelRef(source="local", ref=str(plain_model)), evals(tmp_path)
    with pytest.raises(TunehiveError) as info:
        evaluate_documents_only(
            project,
            "bakim",
            model,
            eval_set,
            actor=ACTOR,
            sink=lambda e: None,
            device="cpu",
            retriever=retriever,
        )
    assert info.value.key == "evaluation.needs_chat_model"


def test_records_before_documents_only_versions_still_read(
    project: Project, make_version: Callable[..., str]
) -> None:
    make_version(project, "bakim", 1, b"weights")
    path = versions_dir(project, "bakim") / "v1" / VERSION_FILE
    data = json.loads(path.read_text(encoding="utf-8"))
    del data["kind"], data["library_versions"]
    data["format_version"] = 1
    old = VersionRecord.model_validate(data)
    assert (old.kind, old.format_version, old.run_id) == ("trained", 1, "run1")

    documents = {**data, "kind": "documents", "run_id": None, "adapter_sha256": None}
    with pytest.raises(ValueError):
        VersionRecord.model_validate(documents)  # format 1 had no documents-only versions
    with pytest.raises(ValueError):
        VersionRecord.model_validate({**data, "format_version": 2, "run_id": None})


def test_an_evaluation_job_is_either_a_run_or_a_base_model(tmp_path: Path) -> None:
    common = {
        "project_root": tmp_path,
        "assistant_id": "a",
        "eval_set_path": tmp_path,
        "actor": "u",
    }
    assert EvaluationJob.model_validate({**common, "run_id": "r1"}).base_model is None
    job = EvaluationJob.model_validate({**common, "base_model": {"ref": "org/model"}})
    assert job.run_id is None
    for invalid in ({}, {"run_id": "r1", "base_model": {"ref": "org/model"}}):
        with pytest.raises(ValueError):
            EvaluationJob.model_validate({**common, **invalid})


# --- packages, the Hub and serving ---------------------------------------------------------


def version_info(folder: Path) -> Any:
    from tunehive.core.knowledge.base import INDEX_FILE, IndexInfo

    return IndexInfo.model_validate_json((folder / INDEX_FILE).read_text(encoding="utf-8"))


def test_the_package_and_serving_have_no_adapter(
    project: Project, tmp_path: Path, tiny_model_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tunehive.core.sync.registry import build_package
    from tunehive.hub.registry import RegistryError, check_package
    from tunehive.hub.serving import unpack_for_serving
    from tunehive.protocol.serving import ChatMessage, GenerateRequest
    from tunehive.serving import model as serving_model

    base = index_documents(project, tmp_path)
    evaluate(project, tmp_path, tiny_model_dir, base)
    create_documents_version(project, "bakim", actor=ACTOR, sink=lambda e: None)
    package = tmp_path / "v1.zip"
    build_package(project, "bakim", "v1", package)
    with zipfile.ZipFile(package) as zipped:
        names = sorted(zipped.namelist())
    assert names == [
        "eval_report.json",
        "knowledge/chunks.jsonl",
        "knowledge/index.json",
        "knowledge/vectors.safetensors",
        "package.json",
        "version.json",
    ]
    checked = check_package(package)
    assert (checked.info.kind, checked.info.run_id, checked.info.adapter_sha256) == (
        "documents",
        None,
        None,
    )

    def repacked(edit: Callable[[dict[str, bytes]], dict[str, bytes]]) -> Path:
        target = tmp_path / "bad.zip"
        with zipfile.ZipFile(package) as old, zipfile.ZipFile(target, "w") as new:
            entries = edit({name: old.read(name) for name in old.namelist()})
            manifest = json.loads(entries["package.json"])
            manifest["files"] = {
                name: hashlib.sha256(data).hexdigest()
                for name, data in entries.items()
                if name != "package.json"
            }
            entries["package.json"] = json.dumps(manifest).encode()
            for name, data in entries.items():
                new.writestr(name, data)
        return target

    def with_index(entries: dict[str, bytes], knowledge_version_id: str) -> dict[str, bytes]:
        index = json.loads(entries["knowledge/index.json"])
        index["knowledge_version_id"] = knowledge_version_id
        return {**entries, "knowledge/index.json": json.dumps(index).encode()}

    def with_version(entries: dict[str, bytes], **changes: Any) -> dict[str, bytes]:
        version = json.loads(entries["version.json"])
        version.update(changes)
        return {**entries, "version.json": json.dumps(version).encode()}

    damaged: list[Callable[[dict[str, bytes]], dict[str, bytes]]] = [
        # An adapter a documents-only version never had would be loaded by serving.
        lambda e: {
            **e,
            "adapter/adapter_model.safetensors": b"w",
            "adapter/adapter_config.json": b"{}",
        },
        lambda e: {k: v for k, v in e.items() if k != "knowledge/vectors.safetensors"},
        lambda e: {**e, "knowledge/extra.txt": b"not part of an index"},
        lambda e: with_index(e, "sha256:other"),
        lambda e: with_version(e, knowledge=None),
        lambda e: with_version(e, run_id="r1"),
        lambda e: with_version(e, format_version=1),
    ]
    for edit in damaged:
        bad = repacked(edit)
        with pytest.raises(RegistryError):
            check_package(bad)

    served_dir = tmp_path / "served"
    unpack_for_serving(package, served_dir)
    assert not (served_dir / "adapter").exists()
    models = tmp_path / "models"
    shutil.copytree(tiny_model_dir, models / "local" / "tiny-gpt2")
    monkeypatch.setattr(
        Retriever,
        "open",
        classmethod(
            lambda cls, folder, settings=None: cls(VectorIndex(folder, version_info(folder)), words)
        ),
    )
    served = serving_model.ServedModel(served_dir, models, "cpu")
    assert not hasattr(served.model, "peft_config")  # the base model alone
    result = served.generate(
        GenerateRequest(
            messages=[ChatMessage(role="user", content="Emniyet valfi basıncı kaç bar?")],
            max_new_tokens=4,
        )
    )
    assert result.sources
    assert result.prompt_tokens > 40
    covered_not = served.generate(
        GenerateRequest(
            messages=[ChatMessage(role="user", content="Uzay gemisi")], max_new_tokens=4
        )
    )
    assert covered_not.text == NOT_FOUND


@pytest.mark.slow
def test_a_trained_version_after_a_documents_only_one(
    project: Project, tmp_path: Path, tiny_model_dir: Path
) -> None:
    """A run is compared with the latest *trained* version: a documents-only version has
    no adapter to compare with. Version numbers continue across both kinds."""
    from tunehive.core.export.export import export_version
    from tunehive.core.training.runner import run_training

    base = index_documents(project, tmp_path)
    evaluate(project, tmp_path, tiny_model_dir, base)
    create_documents_version(project, "bakim", actor=ACTOR, sink=lambda e: None)
    with pytest.raises(TunehiveError) as info:
        export_version(
            project, "bakim", "v1", tmp_path / "out", export_format="adapter", actor=ACTOR
        )
    assert info.value.key == "version.no_adapter"

    data = tmp_path / "data.jsonl"
    rows = [{"instruction": f"Adım {i}?", "output": f"Adım {i} böyle."} for i in range(24)]
    data.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    config = project.prepare_run(
        {
            "model": {"source": "local", "ref": str(tiny_model_dir)},
            "dataset_path": str(data),
            "device": "cpu",
            "lora": {"r": 2, "alpha": 4, "target_modules": ["c_attn"]},
            "max_steps": 1,
            "batch_size": 4,
            "max_length": 48,
            "validation": {"enabled": False},
            "run_id": "r1",
        },
        assistant_id="bakim",
        actor=ACTOR,
        recipe_dir=Path("."),
    )
    run_training(config, lambda e: None)

    def generate(*args: Any, **kwargs: Any) -> dict[str, list[str]]:
        adapters, items = args[4], args[5]
        return {name: ["10 bar"] * len(items) for name in ("base", *adapters)}

    report = evaluate_for_version(
        project,
        "bakim",
        "r1",
        evals(tmp_path),
        actor=ACTOR,
        sink=lambda e: None,
        generate=generate,
        retriever=retriever_for(base),
    )
    assert report.previous_version_id is None
    assert report.summary.compared_with == "base"
    version = create_version(project, "bakim", "r1", actor=ACTOR, sink=lambda e: None)
    assert (version.version_id, version.kind, version.previous_version_id) == (
        "v2",
        "trained",
        "v1",
    )
    assert (versions_dir(project, "bakim") / "v2" / KNOWLEDGE_COPY).is_dir()


def test_the_cli_creates_a_documents_only_version(
    project: Project,
    tmp_path: Path,
    tiny_model_dir: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from tunehive.cli import main

    where = ["--project", str(project.root)]
    evals_file = tmp_path / "evals.jsonl"
    evals_file.write_text('{"prompt": "a", "reference": "b", "check": "exact"}\n', "utf-8")
    bad_options = [
        ["version", "create", "bakim"],  # neither a run nor documents
        ["version", "create", "bakim", "--run", "r1", "--documents-only"],
        ["version", "create", "bakim", "--documents-only", "--eval-set", str(evals_file)],
        ["evaluate", "bakim", "--run", "r1", "--base", "org/m", "--eval-set", str(evals_file)],
    ]
    for argv in bad_options:
        assert main([*argv, *where]) == 2, argv
    capsys.readouterr()

    assert main(["version", "create", "bakim", "--documents-only", *where]) == 1
    assert "Evaluate the base model" in capsys.readouterr().err

    base = index_documents(project, tmp_path)
    evaluate(project, tmp_path, tiny_model_dir, base)
    assert main(["version", "create", "bakim", "--documents-only", *where]) == 0
    out = capsys.readouterr().out
    assert "v1 answers only from the documents, with local/tiny-gpt2 and no training" in out
    assert main(["versions", "bakim", *where]) == 0
    assert "documents only" in capsys.readouterr().out
