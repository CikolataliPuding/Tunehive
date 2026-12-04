"""Finding the right passage among similar documents: headings, room and duplicates."""

import json
from collections.abc import Callable, Sequence
from pathlib import Path

from tunehive.core.knowledge.base import (
    INDEX,
    INDEX_FILE,
    LEGACY_RETRIEVAL,
    Hit,
    IndexInfo,
    KnowledgeBase,
    RetrievalSettings,
)
from tunehive.core.knowledge.chunking import Chunk, chunk_document, document_heading
from tunehive.core.knowledge.documents import Document, Page
from tunehive.core.knowledge.retrieval import Retriever, context_text

REPORT = "CHEM 254\n\nEXPERIMENT NUMBER: {n}\n\nNAME OF THE EXPERIMENT: {name}\n\n{body}"


def report(n: int, name: str, body: str) -> Document:
    return Document(
        name=f"EXP.{n}-rapor.docx",
        sha256=str(n) * 64,
        kind="docx",
        pages=[Page(number=1, text=REPORT.format(n=n, name=name, body=body))],
    )


def test_every_chunk_carries_its_documents_heading() -> None:
    body = "\n\n".join(
        f"Paragraph {i}: the results were recorded carefully." * 3 for i in range(12)
    )
    chunks = chunk_document(report(3, "Vapor Pressure", body))
    assert len(chunks) > 2
    heading = "CHEM 254 | EXPERIMENT NUMBER: 3 | NAME OF THE EXPERIMENT: Vapor Pressure"
    assert document_heading(report(3, "Vapor Pressure", body)).startswith(heading)
    assert {c.heading for c in chunks} == {chunks[0].heading}
    last = chunks[-1]
    assert "EXPERIMENT NUMBER" not in last.text  # deep in the report...
    assert last.search_text.startswith(f"EXP.3-rapor — {heading}")  # ...but it is embedded
    assert last.search_text.endswith(last.text)


def test_old_chunks_without_a_heading_still_read() -> None:
    old = Chunk.model_validate_json(
        json.dumps(
            {
                "chunk_id": "c",
                "document_sha256": "a",
                "document_name": "k.pdf",
                "page": 1,
                "text": "Basınç 10 bar.",
            }
        )
    )
    assert old.heading == "" and old.search_text == "k\n\nBasınç 10 bar."
    assert context_text([_hit(old)]).endswith("[1] (k.pdf, p. 1)\nBasınç 10 bar.")


def test_the_heading_tells_which_report_answers(tmp_path: Path) -> None:
    """Two reports with the same wording: only the heading says which experiment."""
    body = "The calculated value was {v} in this experiment."
    base = KnowledgeBase(tmp_path / "knowledge")
    for n, v in ((3, "23.4 kJ/mol"), (7, "41.2 kJ/mol")):
        path = tmp_path / f"EXP.{n}-rapor.txt"
        path.write_text(
            "\n\n".join(
                [
                    f"EXPERIMENT NUMBER: {n}",
                    *(["Unrelated procedure notes."] * 20),
                    body.format(v=v),
                ]
            ),
            encoding="utf-8",
        )
        base.add(path, "u_1")
    embedded: list[str] = []

    def by_experiment(texts: Sequence[str]) -> list[list[float]]:
        embedded.extend(texts)
        return [
            [1.0, 0.0] if "NUMBER: 3" in t or "Experiment 3" in t else [0.0, 1.0] for t in texts
        ]

    base.build_index(by_experiment, "test", None)
    assert any(t.startswith("EXP.7-rapor — EXPERIMENT NUMBER: 7") for t in embedded)
    hits = Retriever(base.open_index(), by_experiment).retrieve("Value in Experiment 3?")
    assert hits and all(h.chunk.document_name == "EXP.3-rapor.txt" for h in hits)
    assert any("23.4" in h.chunk.text for h in hits)


def test_a_repeated_passage_gives_its_room_to_another(tmp_path: Path) -> None:
    """The same report saved as DOCX and PDF should not fill the context twice."""
    base = KnowledgeBase(tmp_path / "knowledge")
    same = "Emniyet valfi ayda bir test edilir; basınç 10 bar'ı geçmemelidir."
    for name, text in (("a.txt", same), ("b.md", same + " "), ("c.txt", "Yağ 2000 saatte.")):
        (tmp_path / name).write_text(text, encoding="utf-8")
        base.add(tmp_path / name, "u_1")
    base.build_index(_closeness({"a.txt": 1.0, "b.md": 0.99, "c.txt": 0.5}), "test", None)
    index = base.open_index()
    embed = _closeness({})
    names = [h.chunk.document_name for h in Retriever(index, embed).retrieve("valf?")]
    assert names == ["a.txt", "c.txt"]
    no_skip = RetrievalSettings(skip_near_duplicates=False)
    names = [h.chunk.document_name for h in Retriever(index, embed, no_skip).retrieve("valf?")]
    assert names == ["a.txt", "b.md", "c.txt"]


def test_settings_travel_with_the_index_and_old_indexes_keep_theirs(tmp_path: Path) -> None:
    base = KnowledgeBase(tmp_path / "knowledge")
    (tmp_path / "a.txt").write_text("Basınç 10 bar.", encoding="utf-8")
    base.add(tmp_path / "a.txt", "u_1")
    narrow = RetrievalSettings(k=2, max_context_chars=800)
    info = base.build_index(_closeness({}), "test", None, retrieval=narrow)
    assert info.format_version == 2 and info.retrieval == narrow
    assert Retriever(base.open_index(), _closeness({})).settings == narrow

    path = tmp_path / "knowledge" / INDEX / INDEX_FILE
    old = json.loads(path.read_text(encoding="utf-8"))
    old["format_version"] = 1
    del old["retrieval"]
    path.write_text(json.dumps(old), encoding="utf-8")
    assert IndexInfo.model_validate(old).retrieval is None
    assert Retriever(base.open_index(), _closeness({})).settings == LEGACY_RETRIEVAL
    assert (LEGACY_RETRIEVAL.k, LEGACY_RETRIEVAL.max_context_chars) == (4, 3500)


def _closeness(by_document: dict[str, float]) -> Callable[[Sequence[str]], list[list[float]]]:
    """Embeds a passage by its document's closeness to the question [1, 0]."""

    def embed(texts: Sequence[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            first_line = text.split("\n", 1)[0]
            score = next(
                (s for name, s in by_document.items() if first_line.startswith(Path(name).stem)),
                1.0,
            )
            vectors.append([score, (1 - score * score) ** 0.5])
        return vectors

    return embed


def _hit(chunk: Chunk) -> Hit:
    return Hit(chunk=chunk, score=1.0)
