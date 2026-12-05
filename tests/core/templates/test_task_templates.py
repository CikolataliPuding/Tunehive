"""Task templates: the built-in data, and where a template changes what Tunehive does."""

import hashlib
import json
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path

import pytest
from pydantic import ValidationError

from tunehive.cli import main
from tunehive.core.assistants.project import ASSISTANT_FILE, Project
from tunehive.core.assistants.versions import (
    create_documents_version,
    evaluate_documents_only,
    version_knowledge_dir,
)
from tunehive.core.errors import MESSAGES, TunehiveError
from tunehive.core.evaluation.evalset import EvalItem, load_eval_set
from tunehive.core.evaluation.generation import GenerationSettings
from tunehive.core.knowledge.base import INDEX_FILE, IndexInfo, KnowledgeBase, knowledge_folder
from tunehive.core.knowledge.chunking import Chunk
from tunehive.core.knowledge.retrieval import INSTRUCTION, Retriever
from tunehive.core.models.sources import ModelRef, ResolvedModel
from tunehive.core.synthetic.questions import (
    INSTRUCTIONS,
    PROMPTS,
    Candidate,
    QuestionSettings,
    instructions,
    template_settings,
)
from tunehive.core.synthetic.review import eval_row
from tunehive.core.synthetic.run import generate_questions
from tunehive.core.templates import (
    AnswerStyle,
    EvalAdvice,
    ModelAdvice,
    TaskTemplate,
    TemplateRef,
    all_templates,
    answer_instruction,
    get_template,
    latest_template,
    list_templates,
    resolve,
)

ACTOR = "u_test"
MANUAL = (
    "Yağ filtresi 2000 çalışma saatinde bir değiştirilir.\n\n"
    "Emniyet valfi ayda bir test edilir; basınç 10 bar'ı geçmemelidir.\n\n"
    "Hava filtresi her 500 saatte temizlenir."
)
MODEL = ResolvedModel(
    source="hf", load_from="test/model", model_id="test/model", revision="r1", license="mit"
)
MAINTENANCE = TemplateRef(template_id="maintenance-manual", version=1)


def words(texts: Sequence[str]) -> list[list[float]]:
    """A bag-of-words stand-in for the embedding model."""
    vectors = []
    for text in texts:
        vector = [0.0] * 64
        for word in re.findall(r"\w+", text.casefold()):
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % 64] += 1.0
        vectors.append(vector)
    return vectors


@pytest.fixture
def project(tmp_path: Path) -> Project:
    return Project.init(tmp_path / "proj", name="test", actor=ACTOR)


def add_manual(project: Project, assistant_id: str, tmp_path: Path) -> KnowledgeBase:
    manual = tmp_path / "kilavuz.txt"
    manual.write_text(MANUAL, encoding="utf-8")
    base = KnowledgeBase(knowledge_folder(project.assistant_dir(assistant_id)))
    base.add(manual, ACTOR)
    return base


# --- the built-in templates ----------------------------------------------------------


def test_the_four_templates_are_listed_in_order() -> None:
    ids = [t.template_id for t in list_templates()]
    assert ids == ["general-qa", "maintenance-manual", "soc-assistant", "course-assistant"]


@pytest.mark.parametrize("template", all_templates(), ids=str)
def test_every_template_is_usable(template: TaskTemplate) -> None:
    assert template.questions.prompt_id in PROMPTS
    assert template.models.fits(template.models.min_params_b)
    assert all(text.strip() for text in template.user_texts())
    assert answer_instruction(template.answer).startswith("Answer using only")


def test_versions_are_unique() -> None:
    refs = [t.ref for t in all_templates()]
    assert len(refs) == len(set(refs))


def test_the_general_template_keeps_tunehives_defaults() -> None:
    general = latest_template("general-qa")
    assert answer_instruction(general.answer) == INSTRUCTION
    assert answer_instruction(AnswerStyle()) == INSTRUCTION
    assert general.evaluation == EvalAdvice()
    assert general.questions.focus == ()


def test_a_style_becomes_an_instruction() -> None:
    style = AnswerStyle(say_unknown=False, cite_sources=False, concise=True, rules=("Be kind.",))
    text = answer_instruction(style)
    assert text == (
        "Answer using only the numbered passages below. Keep the answer short and to the "
        "point. Be kind."
    )


def test_templates_are_found_by_id_and_exact_version() -> None:
    assert get_template(MAINTENANCE).title == "Maintenance manual assistant"
    assert resolve(None) is None
    with pytest.raises(TunehiveError) as newer:
        get_template(TemplateRef(template_id="maintenance-manual", version=99))
    assert newer.value.key == "template.not_found"
    with pytest.raises(TunehiveError) as unknown:
        latest_template("nope")
    assert unknown.value.key == "template.unknown"
    assert {"template.not_found", "template.unknown"} <= MESSAGES.keys()


def test_bad_template_data_is_refused() -> None:
    with pytest.raises(ValidationError):
        ModelAdvice(min_params_b=8, max_params_b=1)
    with pytest.raises(ValidationError):
        TemplateRef(template_id="../etc", version=1)
    with pytest.raises(ValidationError):
        QuestionSettings(prompt_id="qa-v0")


def test_model_sizes_allow_rounded_names() -> None:
    advice = ModelAdvice(min_params_b=0.5, max_params_b=8)
    assert advice.fits(0.49)  # Qwen2.5-0.5B
    assert advice.fits(7.6)  # Qwen2.5-7B
    assert not advice.fits(14.7)


# --- assistants ------------------------------------------------------------------------


def test_an_assistant_records_its_template(project: Project) -> None:
    project.create_assistant("Pompa", actor=ACTOR, sink=lambda e: None, template=MAINTENANCE)
    assert project.get_assistant("pompa").template == MAINTENANCE
    saved = json.loads((project.assistant_dir("pompa") / ASSISTANT_FILE).read_text("utf-8"))
    assert saved["template"] == {"template_id": "maintenance-manual", "version": 1}


def test_assistants_without_a_template_keep_their_file_format(project: Project) -> None:
    project.create_assistant("Düz", actor=ACTOR, sink=lambda e: None)
    path = project.assistant_dir("duz") / ASSISTANT_FILE
    assert "template" not in json.loads(path.read_text("utf-8"))
    assert project.get_assistant("duz").template is None


# --- answers from documents ------------------------------------------------------------


def test_the_template_instruction_travels_with_the_index(project: Project, tmp_path: Path) -> None:
    project.create_assistant("Pompa", actor=ACTOR, sink=lambda e: None, template=MAINTENANCE)
    base = add_manual(project, "pompa", tmp_path)
    template = get_template(MAINTENANCE)
    instruction = answer_instruction(template.answer)
    info = base.build_index(
        words,
        "test/words",
        "r1",
        min_score=0.2,
        not_found_answer=template.not_found_answer,
        answer_instruction=instruction,
    )
    assert info.answer_instruction == instruction
    context, found = Retriever(base.open_index(), words).context("Emniyet valfi kaç bar?")
    assert found
    assert context.startswith(instruction + "\n\n[1]")
    assert "numbered steps" in context
    assert base.open_index().info.not_found_answer.startswith("The manuals don't cover this")


def test_an_index_without_a_template_is_unchanged(project: Project, tmp_path: Path) -> None:
    project.create_assistant("Düz", actor=ACTOR, sink=lambda e: None)
    base = add_manual(project, "duz", tmp_path)
    base.build_index(words, "test/words", "r1", min_score=0.2)
    saved = json.loads((base.folder / "index" / INDEX_FILE).read_text("utf-8"))
    assert "answer_instruction" not in saved
    context, _ = Retriever(base.open_index(), words).context("Emniyet valfi kaç bar?")
    assert context.startswith(INSTRUCTION + "\n\n[1]")


# --- writing questions and checking answers ---------------------------------------------


def passage() -> Chunk:
    return Chunk(
        chunk_id="c1",
        document_sha256="d1",
        document_name="manual.pdf",
        page=3,
        text="The oil is changed every 2000 hours.",
        heading="",
    )


def test_without_focus_the_prompt_is_unchanged() -> None:
    chunk = passage()
    expected = INSTRUCTIONS.format(
        document="manual.pdf", heading="", count=3, text=chunk.text, focus=""
    )
    assert instructions(chunk, 3) == expected
    assert "{focus}" not in expected


def test_a_templates_focus_is_added_to_the_rules() -> None:
    template = get_template(MAINTENANCE)
    settings = template_settings(template, count=10)
    assert settings.count == 10
    assert settings.focus == template.questions.focus
    text = instructions(passage(), 3, settings)
    focus_line = "\n- " + template.questions.focus[0] + "\n"
    assert focus_line in text
    assert template_settings(None, count=10) == QuestionSettings(count=10)


class StandIn:
    """A question-writing model that remembers what it was asked."""

    def __init__(self) -> None:
        self.asked: list[EvalItem] = []

    def __call__(
        self,
        resolved: ResolvedModel,
        device: str,
        settings: GenerationSettings,
        cancel_requested: Callable[[], bool],
    ) -> AbstractContextManager[Callable[[Sequence[EvalItem]], list[str]]]:
        return self._loaded()

    @contextmanager
    def _loaded(self) -> Iterator[Callable[[Sequence[EvalItem]], list[str]]]:
        def ask(items: Sequence[EvalItem]) -> list[str]:
            self.asked.extend(items)
            reply = [{"question": "How often is the oil filter changed?", "answer": "2000"}]
            return [json.dumps(reply)] * len(items)

        yield ask


def test_a_generation_records_the_template(project: Project, tmp_path: Path) -> None:
    project.create_assistant("Pompa", actor=ACTOR, sink=lambda e: None, template=MAINTENANCE)
    add_manual(project, "pompa", tmp_path)
    template = get_template(MAINTENANCE)
    model = StandIn()
    record = generate_questions(
        project,
        "pompa",
        MODEL,
        actor=ACTOR,
        sink=lambda e: None,
        settings=template_settings(template, count=1, min_passage_chars=10),
        load_model=model,
    )
    assert record.template == MAINTENANCE
    assert record.prompt_id == "qa-v2"
    assert record.settings.focus == template.questions.focus
    assert template.questions.focus[0] in model.asked[0].prompt


def candidate(answer: str) -> Candidate:
    return Candidate(
        id="c1",
        split="eval",
        question="How often?",
        answer=answer,
        document="manual.pdf",
        page=1,
        chunk_id="c1",
    )


def test_eval_checks_follow_the_template() -> None:
    assert eval_row(candidate("Every week."))["check"] == "rouge_l"
    semantic = EvalAdvice(text_check="semantic", number_check="rouge_l")
    assert eval_row(candidate("Every week."), semantic)["check"] == "semantic"
    row = eval_row(candidate("Every 2000 hours."), semantic)
    assert (row["check"], row["reference"]) == ("rouge_l", "Every 2000 hours.")
    assert eval_row(candidate("Every 2000 hours."))["check"] == "regex"


# --- the command line ------------------------------------------------------------------


def test_the_cli_creates_an_assistant_from_a_template(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = tmp_path / "proj"
    assert main(["init", str(folder)]) == 0
    assert main(["assistant", "templates"]) == 0
    listing = capsys.readouterr().out
    assert "soc-assistant" in listing
    assert "Security operations (SOC) assistant (version 1)" in listing

    command = ["assistant", "create", "SOC", "--template", "soc-assistant"]
    assert main([*command, "--project", str(folder)]) == 0
    out = capsys.readouterr().out
    assert "Task template: Security operations (SOC) assistant (version 1)" in out
    assert "3B to 14B parameters" in out
    assert Project.open(folder).get_assistant("soc").template == TemplateRef(
        template_id="soc-assistant", version=1
    )


# --- versions --------------------------------------------------------------------------


def plain_answers(
    resolved: ResolvedModel,
    device_preference: str,
    item_sets: Mapping[str, Sequence[EvalItem]],
    settings: GenerationSettings,
    cancel_requested: Callable[[], bool] = lambda: False,
) -> dict[str, list[str]]:
    """Base-model answers without a model: what each item was asked, to check it."""
    return {name: [item.input for item in items] for name, items in item_sets.items()}


def test_a_version_records_the_template(
    project: Project, tmp_path: Path, tiny_model_dir: Path
) -> None:
    project.create_assistant("Pompa", actor=ACTOR, sink=lambda e: None, template=MAINTENANCE)
    base = add_manual(project, "pompa", tmp_path)
    instruction = answer_instruction(get_template(MAINTENANCE).answer)
    base.build_index(words, "test/words", "r1", min_score=0.2, answer_instruction=instruction)
    evals = tmp_path / "evals.jsonl"
    row = {"prompt": "Emniyet valfi kaç bar?", "check": "contains", "keywords": ["10"]}
    evals.write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
    evaluate_documents_only(
        project,
        "pompa",
        ModelRef(source="local", ref=str(tiny_model_dir)),
        load_eval_set(evals),
        actor=ACTOR,
        sink=lambda e: None,
        generate=plain_answers,
        retriever=Retriever(base.open_index(), words),
    )
    version = create_documents_version(project, "pompa", actor=ACTOR, sink=lambda e: None)
    assert version.template == MAINTENANCE
    copy = version_knowledge_dir(project, version) / INDEX_FILE
    assert IndexInfo.model_validate_json(copy.read_text("utf-8")).answer_instruction == instruction
