"""Answering with an assistant's documents: evaluation, versions, packages and serving.

A tiny model is trained on the CPU; the documents are indexed with a bag-of-words
stand-in for the embedding model, so nothing is downloaded.
"""

import hashlib
import json
import re
import shutil
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import pytest

from tunehive.core.assistants.project import Project
from tunehive.core.assistants.versions import (
    KNOWLEDGE_COPY,
    assistant_retriever,
    create_version,
    evaluate_for_version,
    versions_dir,
)
from tunehive.core.errors import TunehiveError
from tunehive.core.evaluation.evalset import EvalItem, load_eval_set
from tunehive.core.evaluation.generation import GenerationSettings
from tunehive.core.knowledge.base import INDEX, KnowledgeBase, VectorIndex, knowledge_folder
from tunehive.core.knowledge.retrieval import INSTRUCTION, Retriever, context_text
from tunehive.core.models.sources import ResolvedModel
from tunehive.core.training.runner import run_training
from tunehive.protocol.serving import ChatMessage, GenerateRequest

ACTOR = "u_test"
MANUAL = (
    "Yağ filtresi 2000 çalışma saatinde bir değiştirilir.\n\n"
    "Emniyet valfi ayda bir test edilir; basınç 10 bar'ı geçmemelidir.\n\n"
    "Hava filtresi her 500 saatte temizlenir."
)


def words(texts: Sequence[str]) -> list[list[float]]:
    vectors = []
    for text in texts:
        vector = [0.0] * 64
        for word in re.findall(r"\w+", text.casefold()):
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % 64] += 1.0
        vectors.append(vector)
    return vectors


class Asked:
    """A stand-in for generation that remembers the questions it was given."""

    def __init__(self) -> None:
        self.items: list[EvalItem] = []

    def __call__(
        self,
        resolved: ResolvedModel,
        method: Literal["lora", "qlora"],
        dataset_format: Literal["instruction", "chat"],
        device_preference: str,
        adapters: Mapping[str, Path],
        items: Sequence[EvalItem],
        settings: GenerationSettings,
        cancel_requested: Callable[[], bool] = lambda: False,
    ) -> dict[str, list[str]]:
        self.items = list(items)
        return {name: ["10 bar"] * len(items) for name in ("base", *adapters)}


@pytest.fixture
def project(tmp_path: Path, tiny_model_dir: Path) -> Project:
    project = Project.init(tmp_path / "proj", name="test", actor=ACTOR)
    project.create_assistant("Bakım", actor=ACTOR, sink=lambda e: None)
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
    return project


def index_documents(project: Project, tmp_path: Path) -> KnowledgeBase:
    manual = tmp_path / "kilavuz.txt"
    manual.write_text(MANUAL, encoding="utf-8")
    base = KnowledgeBase(knowledge_folder(project.assistant_dir("bakim")))
    base.add(manual, ACTOR)
    base.build_index(words, "test/words", "r1")
    return base


def retriever_for(base: KnowledgeBase) -> Retriever:
    return Retriever(base.open_index(), words)


def evals(tmp_path: Path) -> Any:
    path = tmp_path / "evals.jsonl"
    rows = [
        {
            "prompt": "Emniyet valfi basıncı en fazla kaç bar?",
            "check": "contains",
            "keywords": ["10"],
        },
        {"prompt": "Kendi bağlamı olan soru", "input": "Bağlam burada.", "check": "json"},
    ]
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    return load_eval_set(path)


def test_evaluation_gives_every_question_its_passages(project: Project, tmp_path: Path) -> None:
    base = index_documents(project, tmp_path)
    asked = Asked()
    report = evaluate_for_version(
        project,
        "bakim",
        "r1",
        evals(tmp_path),
        actor=ACTOR,
        sink=lambda e: None,
        generate=asked,
        retriever=retriever_for(base),
    )
    first, second = asked.items
    assert first.input.startswith(INSTRUCTION)
    assert "[1] (kilavuz.txt, p. 1)" in first.input and "10 bar" in first.input
    assert second.input == "Bağlam burada."  # a question's own context is kept
    info = base.index_info()
    assert info is not None and report.knowledge_version_id == info.knowledge_version_id


def test_documents_without_a_current_index_are_refused(project: Project, tmp_path: Path) -> None:
    assert assistant_retriever(project, "bakim") is None  # no documents: plain answers
    base = index_documents(project, tmp_path)
    more = tmp_path / "ek.txt"
    more.write_text("Kayış gerginliği haftada bir kontrol edilir.", encoding="utf-8")
    base.add(more, ACTOR)
    with pytest.raises(TunehiveError) as info:
        assistant_retriever(project, "bakim")
    assert info.value.key == "knowledge.index_outdated"


def test_a_version_keeps_its_own_index(project: Project, tmp_path: Path) -> None:
    base = index_documents(project, tmp_path)
    evaluate_for_version(
        project,
        "bakim",
        "r1",
        evals(tmp_path),
        actor=ACTOR,
        sink=lambda e: None,
        generate=Asked(),
        retriever=retriever_for(base),
    )
    version = create_version(project, "bakim", "r1", actor=ACTOR, sink=lambda e: None)
    assert version.knowledge is not None
    assert (version.knowledge.documents, version.knowledge.embedding_model_id) == (1, "test/words")
    copy = versions_dir(project, "bakim") / "v1" / KNOWLEDGE_COPY
    assert sorted(p.name for p in copy.iterdir()) == [
        "chunks.jsonl",
        "index.json",
        "vectors.safetensors",
    ]
    # The version answers with its own copy, even if the documents change later.
    shutil.rmtree(base.folder / INDEX)
    info = base.index_info()
    assert info is None
    copied = VectorIndex(copy, version_info(copy))
    assert copied.search(words(["emniyet valfi"])[0], 1)[0].chunk.document_name == "kilavuz.txt"


def test_changed_documents_after_evaluation_need_a_new_evaluation(
    project: Project, tmp_path: Path
) -> None:
    base = index_documents(project, tmp_path)
    evaluate_for_version(
        project,
        "bakim",
        "r1",
        evals(tmp_path),
        actor=ACTOR,
        sink=lambda e: None,
        generate=Asked(),
        retriever=retriever_for(base),
    )
    more = tmp_path / "ek.txt"
    more.write_text("Kayış gerginliği haftada bir kontrol edilir.", encoding="utf-8")
    base.add(more, ACTOR)
    base.build_index(words, "test/words", "r1")
    with pytest.raises(TunehiveError) as info:
        create_version(project, "bakim", "r1", actor=ACTOR, sink=lambda e: None)
    assert info.value.key == "version.knowledge_changed"


def test_the_version_package_and_serving_use_the_index(
    project: Project,
    tmp_path: Path,
    tiny_model_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import zipfile

    from tunehive.core.sync.registry import build_package
    from tunehive.hub.registry import check_package
    from tunehive.hub.serving import unpack_for_serving
    from tunehive.serving import model as serving_model

    base = index_documents(project, tmp_path)
    evaluate_for_version(
        project,
        "bakim",
        "r1",
        evals(tmp_path),
        actor=ACTOR,
        sink=lambda e: None,
        generate=Asked(),
        retriever=retriever_for(base),
    )
    create_version(project, "bakim", "r1", actor=ACTOR, sink=lambda e: None)
    package = tmp_path / "v1.zip"
    build_package(project, "bakim", "v1", package)
    with zipfile.ZipFile(package) as zipped:
        assert "knowledge/vectors.safetensors" in zipped.namelist()
    checked = check_package(package)
    assert checked.info.knowledge is not None

    served_dir = tmp_path / "served"
    unpack_for_serving(package, served_dir)
    assert (served_dir / "knowledge" / "index.json").is_file()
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
    result = served.generate(
        GenerateRequest(
            messages=[ChatMessage(role="user", content="Emniyet valfi basıncı kaç bar?")],
            max_new_tokens=4,
        )
    )
    assert next((s.number, s.document, s.page) for s in result.sources) == (1, "kilavuz.txt", 1)
    assert result.prompt_tokens > 40  # the passages are in the prompt


def test_chat_prompts_put_the_passages_before_the_question() -> None:
    from tunehive.serving.model import render_chat

    class Template:
        def apply_chat_template(self, turns: list[dict[str, str]], **_: object) -> str:
            return json.dumps(turns, ensure_ascii=False)

    messages = [
        ChatMessage(role="user", content="Önceki soru"),
        ChatMessage(role="assistant", content="Önceki cevap"),
        ChatMessage(role="user", content="Basınç kaç bar?"),
    ]
    turns = json.loads(render_chat(Template(), messages, "chat", "PASAJLAR"))
    assert turns[0]["content"] == "Önceki soru"
    assert turns[2]["content"] == "PASAJLAR\n\nBasınç kaç bar?"
    assert context_text([]) == INSTRUCTION


def version_info(folder: Path) -> Any:
    from tunehive.core.knowledge.base import INDEX_FILE, IndexInfo

    return IndexInfo.model_validate_json((folder / INDEX_FILE).read_text(encoding="utf-8"))


def test_a_question_the_documents_dont_cover_is_answered_not_found(
    project: Project, tmp_path: Path
) -> None:
    manual = tmp_path / "kilavuz.txt"
    manual.write_text(MANUAL, encoding="utf-8")
    base = KnowledgeBase(knowledge_folder(project.assistant_dir("bakim")))
    base.add(manual, ACTOR)
    info = base.build_index(
        words, "test/words", "r1", min_score=0.2, not_found_answer="Belgelerde bulamadım."
    )
    assert (info.min_score, info.not_found_answer) == (0.2, "Belgelerde bulamadım.")
    retriever = retriever_for(base)
    assert retriever.context("Uzay gemisi") == ("", [])
    assert retriever.context("Emniyet valfi kaç bar?")[1]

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
    asked = Asked()
    report = evaluate_for_version(
        project,
        "bakim",
        "r1",
        load_eval_set(path),
        actor=ACTOR,
        sink=lambda e: None,
        generate=asked,
        retriever=retriever,
    )
    assert [item.prompt for item in asked.items] == ["Emniyet valfi basıncı en fazla kaç bar?"]
    pizza = report.items[1].results
    assert {name: result.answer for name, result in pizza.items()} == {
        "base": "Belgelerde bulamadım.",
        "candidate": "Belgelerde bulamadım.",
    }
    assert all(result.passed for result in pizza.values())


def test_an_index_built_before_the_threshold_never_says_not_found(
    project: Project, tmp_path: Path
) -> None:
    base = index_documents(project, tmp_path)
    info_file = base.folder / INDEX / "index.json"
    data = json.loads(info_file.read_text(encoding="utf-8"))
    for key in ("min_score", "not_found_answer"):
        data.pop(key)
    info_file.write_text(json.dumps(data), encoding="utf-8")
    assert retriever_for(base).context("Uzay gemisi")[1]
