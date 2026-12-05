"""Question and answer pairs from documents: passages, replies, checks and the run.

A stand-in replaces the model, so nothing is downloaded or loaded.
"""

import json
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path

import pytest

from tunehive.core.assistants.project import Project
from tunehive.core.errors import TunehiveError
from tunehive.core.evaluation.evalset import EvalItem
from tunehive.core.evaluation.generation import GenerationSettings
from tunehive.core.jobs.child import JobCancelledError
from tunehive.core.knowledge.base import KnowledgeBase, knowledge_folder
from tunehive.core.knowledge.chunking import Chunk
from tunehive.core.models.sources import ResolvedModel
from tunehive.core.synthetic.process import PROGRESS_PREFIX, QuestionJob, parse_progress
from tunehive.core.synthetic.questions import (
    Candidate,
    Pair,
    QuestionSettings,
    check_pair,
    instructions,
    order_passages,
    parse_pairs,
    passage_split,
    remove_overlaps,
)
from tunehive.core.synthetic.run import (
    generate_questions,
    list_generations,
    questions_dir,
    read_generation,
)
from tunehive.protocol.events import Event, QuestionsGenerated, parse_event

ACTOR = "u_test"
MODEL = ResolvedModel(
    source="hf", load_from="test/model", model_id="test/model", revision="r1", license="mit"
)
PASSAGE = (
    "Deney 4'te kuru piknometrenin kütlesi 24,16 g olarak ölçüldü. Su ile dolu "
    "piknometrenin kütlesi 49,32 g idi ve sıcaklık 22 °C olarak kaydedildi. Ölçümler "
    "üç kez tekrarlandı ve ortalama değer rapora yazıldı."
)


def chunk(n: int, text: str = PASSAGE, document: str = "d1") -> Chunk:
    return Chunk(
        chunk_id=f"chunk{n}",
        document_sha256=document,
        document_name=f"{document}.docx",
        page=1,
        text=text,
        heading="EXPERIMENT NUMBER: 4",
    )


# --- the checks ------------------------------------------------------------------------


def test_answers_must_come_from_the_passage() -> None:
    good = Pair(question="Deney 4'te kuru piknometre kaç gram geldi?", answer="24.16 g")
    assert check_pair(good, PASSAGE) is None  # 24,16 in the passage is 24.16
    words_only = Pair(
        question="Sıcaklık nasıl kaydedildi?", answer="Sıcaklık 22 °C olarak kaydedildi."
    )
    assert check_pair(words_only, PASSAGE) is None
    made_up = Pair(question="Deney 4'te kütle kaç gramdı?", answer="25.40 g")
    assert check_pair(made_up, PASSAGE) == "number_not_in_passage"
    elsewhere = Pair(
        question="Deneyde hangi çözücü kullanıldı?", answer="Etanol ve aseton karışımı kullanıldı."
    )
    assert check_pair(elsewhere, PASSAGE) == "not_in_passage"
    assert check_pair(Pair(question="Ne?", answer="24.16"), PASSAGE) == "too_short"
    long_answer = Pair(question="Kütle neydi peki?", answer="piknometre " * 80)
    assert check_pair(long_answer, PASSAGE) == "too_long"


def test_questions_that_need_their_passage_are_kept_out() -> None:
    vague = [
        "What is the purpose of this experiment?",
        "What is the purpose of the experiment?",
        "What value is given in the table?",
        "Bu deneyin amacı nedir?",
        "Metinde hangi sıcaklık geçiyor?",
    ]
    for question in vague:
        assert check_pair(Pair(question=question, answer="22 °C"), PASSAGE) == "needs_context"
    named = Pair(question="Deney 4'te sıcaklık kaç °C kaydedildi?", answer="22 °C")
    assert check_pair(named, PASSAGE) is None
    numbered = Pair(question="What temperature was recorded in the experiment 4?", answer="22 °C")
    assert check_pair(numbered, PASSAGE) is None


def test_questions_about_sources_are_kept_out() -> None:
    about = [
        "Who wrote the book 'Physical chemistry'?",
        "Which edition of the textbook was used?",
        "Who wrote the reference [1]?",
        "What is the name of the laboratory?",
        "Kaynakçada hangi kitap var?",
        "Raporun yazarı kimdir?",
    ]
    for question in about:
        assert check_pair(Pair(question=question, answer="Levine"), "Levine") == "about_sources"
    content = Pair(question="Deney 4'te piknometre neden kullanıldı?", answer="piknometre")
    assert check_pair(content, PASSAGE) is None


def test_the_heading_counts_as_what_the_model_saw(project: Project, tmp_path: Path) -> None:
    """An answer taken from the heading is not an invention, even in a later passage."""
    project.create_assistant("Gaz", actor=ACTOR, sink=lambda e: None)
    report = tmp_path / "sf.txt"
    body = "Gazın hacmi basınç altında yavaşça azaltıldı ve faz sınırı izlendi. " * 30
    report.write_text(f"CRITICAL POINT DETERMINATION FOR SF6\n\n{body}", encoding="utf-8")
    KnowledgeBase(knowledge_folder(project.assistant_dir("gaz"))).add(report, ACTOR)
    model = StandIn(pairs=[("Hangi gazın kritik noktası belirlendi?", "SF6 gazının.")])
    record = generate_questions(
        project,
        "gaz",
        MODEL,
        actor=ACTOR,
        sink=lambda e: None,
        settings=QuestionSettings(count=10, per_passage=1, eval_share=0.0),
        load_model=model,
    )
    assert record.passages_asked > 1  # SF6 is only in the first passage's text
    assert record.rejected.get("number_not_in_passage", 0) == 0


def test_turkish_suffixes_still_match() -> None:
    passage = "Basınç göstergesi her hafta kontrol edilir."
    pair = Pair(question="Gösterge ne sıklıkla kontrol edilir?", answer="Basıncı haftada bir.")
    assert check_pair(pair, passage) is None  # basıncı/basınç, haftada/hafta


def test_replies_are_read_with_or_without_extra_text() -> None:
    fenced = '```json\n[{"question": "Q one?", "answer": "A1"}, {"question": "Q2?"}]\n```'
    assert parse_pairs(fenced) == [Pair(question="Q one?", answer="A1")]
    chatty = 'Sure! Here they are:\n[{"question": " Q? ", "answer": " A "}]\nHope this helps.'
    assert parse_pairs(chatty) == [Pair(question="Q?", answer="A")]
    broken_list = '[{"question": "Q1?", "answer": "A1"}, {"question": "Q2?", "answer": "A2"'
    assert parse_pairs(broken_list) == [Pair(question="Q1?", answer="A1")]
    assert parse_pairs("I can't do that.") == []


def test_the_instructions_name_the_document_and_heading() -> None:
    text = instructions(chunk(1), 3)
    assert 'document "d1.docx" (EXPERIMENT NUMBER: 4)' in text
    assert "Write 3 questions" in text
    assert PASSAGE in text
    assert '[{"question": "...", "answer": "..."}]' in text


# --- passages and sides ----------------------------------------------------------------


def test_passages_are_spread_over_documents_and_stable() -> None:
    chunks = [chunk(i, f"{PASSAGE} Ölçüm {i}.", document=f"d{i % 3}") for i in range(9)]
    settings = QuestionSettings(eval_share=0.0)
    ordered = order_passages(chunks, settings)
    assert len({c.document_sha256 for c, _ in ordered[:3]}) == 3  # one per document first
    assert ordered == order_passages(list(reversed(chunks)), settings)
    other_seed = order_passages(chunks, QuestionSettings(eval_share=0.0, seed=1))
    assert [c.chunk_id for c, _ in other_seed] != [c.chunk_id for c, _ in ordered]
    short = order_passages([chunk(1, "Kısa başlık.")], settings)
    assert short == []


def test_training_never_uses_a_passage_that_repeats_an_evaluation_one() -> None:
    settings = QuestionSettings(eval_share=0.5)
    texts = [f"Bölüm {i}: " + " ".join(f"kelime{i}x{j}" for j in range(40)) for i in range(40)]
    chunks = [chunk(i, texts[i]) for i in range(40)]
    eval_chunk = next(c for c in chunks if passage_split(c, settings) == "eval")
    copy = next(  # the same passage again, in another document, on the training side
        c
        for n in range(100, 200)
        if passage_split(c := chunk(n, eval_chunk.text, document="pdf-copy"), settings) == "train"
    )
    ordered = order_passages([*chunks, copy], settings)
    assert {split for _, split in ordered} == {"train", "eval"}
    assert copy.chunk_id not in {c.chunk_id for c, _ in ordered}


def test_repeated_and_shared_questions_are_kept_out() -> None:
    def candidate(n: int, split: str, question: str) -> Candidate:
        return Candidate.model_validate(
            {
                "id": f"c{n}",
                "split": split,
                "question": question,
                "answer": "A",
                "document": "d",
                "page": 1,
                "chunk_id": "x",
            }
        )

    marked = remove_overlaps(
        [
            candidate(1, "train", "Kütle kaç gram?"),
            candidate(2, "eval", "kütle KAÇ gram"),
            candidate(3, "eval", "Sıcaklık kaç derece?"),
            candidate(4, "eval", "Sıcaklık kaç derece?"),
        ]
    )
    assert [c.rejected for c in marked] == ["same_as_eval", None, None, "duplicate"]


# --- a whole generation ----------------------------------------------------------------


@pytest.fixture
def project(tmp_path: Path) -> Project:
    project = Project.init(tmp_path / "proj", name="test", actor=ACTOR)
    project.create_assistant("Lab", actor=ACTOR, sink=lambda e: None)
    base = KnowledgeBase(knowledge_folder(project.assistant_dir("lab")))
    for n in range(6):
        path = tmp_path / f"rapor{n}.txt"
        # Different notes per report, so no report repeats another one.
        notes = " ".join(f"not{n}x{j}" for j in range(40))
        path.write_text(f"EXPERIMENT NUMBER: {n}\n\n{PASSAGE} {notes}", encoding="utf-8")
        base.add(path, ACTOR)
    return project


class StandIn:
    """Replies as a model would: a good pair, a made-up one, and sometimes nothing."""

    def __init__(self, pairs: list[tuple[str, str]] | None = None) -> None:
        self.asked: list[EvalItem] = []
        self.loaded = 0
        self.pairs = pairs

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
        self.loaded += 1

        def ask(items: Sequence[EvalItem]) -> list[str]:
            replies = []
            for item in items:
                self.asked.append(item)
                if self.pairs is not None:
                    replies.append(
                        json.dumps([{"question": q, "answer": a} for q, a in self.pairs])
                    )
                    continue
                if len(self.asked) % 4 == 0:
                    replies.append("Sorry, I can't.")
                    continue
                number = len(self.asked)
                pairs = [
                    {"question": f"Soru {number}: piknometre kaç gram?", "answer": "24,16 g"},
                    {"question": f"Soru {number}: su ile kaç gram?", "answer": "99.99 g"},
                ]
                replies.append(json.dumps(pairs, ensure_ascii=False))
            return replies

        yield ask


def test_a_generation_keeps_checked_pairs_with_their_source(project: Project) -> None:
    events: list[Event] = []
    progress: list[tuple[int, int, int, int]] = []
    model = StandIn()
    record = generate_questions(
        project,
        "lab",
        MODEL,
        actor=ACTOR,
        sink=events.append,
        settings=QuestionSettings(count=3, per_passage=2, eval_share=0.3, batch_size=2),
        generation_id="q-test",
        load_model=model,
        progress=lambda *p: progress.append(p),
    )
    assert model.loaded == 1
    assert model.asked[0].system
    assert record.status == "finished"
    assert record.model.model_id == "test/model"
    assert sum(record.kept.values()) >= 3  # stopped once enough pairs passed
    assert record.passages_asked < record.passages_available
    assert record.rejected == {
        "number_not_in_passage": record.generated - sum(record.kept.values())
    }
    assert progress[-1][0] >= 3
    assert progress[-1][1] == 3

    saved, candidates = read_generation(questions_dir(project, "lab") / "q-test")
    assert saved == record
    kept = [c for c in candidates if c.rejected is None]
    assert all(c.answer == "24,16 g" and c.review == "pending" for c in kept)
    assert all(c.document.startswith("rapor") and c.page == 1 for c in candidates)
    assert list_generations(project, "lab") == [record]

    (event,) = events
    assert isinstance(event, QuestionsGenerated)
    assert event.payload.kept_train + event.payload.kept_eval == sum(record.kept.values())
    dumped = event.model_dump_json()
    assert "piknometre" not in dumped
    assert "rapor" not in dumped  # counts only
    assert parse_event(dumped) == event


def test_cancelling_keeps_what_was_written(project: Project) -> None:
    model = StandIn()
    asked = iter([False, False, True])
    with pytest.raises(JobCancelledError):
        generate_questions(
            project,
            "lab",
            MODEL,
            actor=ACTOR,
            sink=lambda e: None,
            settings=QuestionSettings(count=100, batch_size=1),
            generation_id="q-stop",
            load_model=model,
            cancel_requested=lambda: next(asked, True),
        )
    record, candidates = read_generation(questions_dir(project, "lab") / "q-stop")
    assert record.status == "cancelled"
    assert record.passages_asked == 2
    assert candidates


def test_no_documents_or_no_usable_passages(project: Project, tmp_path: Path) -> None:
    project.create_assistant("Boş", actor=ACTOR, sink=lambda e: None)
    with pytest.raises(TunehiveError) as empty:
        generate_questions(project, "bos", MODEL, actor=ACTOR, sink=lambda e: None)
    assert empty.value.key == "knowledge.no_documents"
    long_only = QuestionSettings(min_passage_chars=5000)
    model = StandIn()
    with pytest.raises(TunehiveError) as short:
        generate_questions(
            project,
            "lab",
            MODEL,
            actor=ACTOR,
            sink=lambda e: None,
            settings=long_only,
            load_model=model,
        )
    assert short.value.key == "questions.no_passages"
    assert not questions_dir(project, "lab").exists()


def test_job_ids_and_progress_lines(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        QuestionJob(
            project_root=tmp_path,
            assistant_id="lab",
            generation_id="../escape",
            model={"ref": "test/model"},  # type: ignore[arg-type]
            actor=ACTOR,
        )
    assert parse_progress(f"{PROGRESS_PREFIX}3 50 8 120") == (3, 50, 8, 120)
    assert parse_progress(f"{PROGRESS_PREFIX}three") is None
    assert parse_progress("some library warning") is None
