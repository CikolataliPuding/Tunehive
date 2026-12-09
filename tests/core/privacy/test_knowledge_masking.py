"""Personal data in an assistant's documents: scanned, and masked in the passages."""

import hashlib
import json
import re
from collections.abc import Sequence
from pathlib import Path

import pytest

from tunehive.cli import main
from tunehive.core.errors import TunehiveError
from tunehive.core.evaluation import embeddings
from tunehive.core.knowledge.base import KnowledgeBase
from tunehive.core.privacy.masking import CustomDetector, MaskingProfile, Rule

REPORT = """Deney raporu: Sarkaç

Hazırlayan: Zeynep Ak (zeynep.ak@ogrenci.edu.tr), öğrenci no 2104567.

Periyot 2,01 s ölçüldü. Sorular için zeynep.ak@ogrenci.edu.tr adresine yazın.

Danışman telefonu 0532 123 45 67, TC 10000000146 kayıtlıdır."""

PROFILE = MaskingProfile(
    name="Raporlar",
    custom=[CustomDetector(name="names", words=["Zeynep Ak"])],
    rules=[
        Rule(detector="names", action="mask", tag="ISIM"),
        Rule(detector="email", action="mask", style="pseudonym"),
        Rule(detector="id_number", action="remove_row"),
    ],
)


def word_embedder(texts: Sequence[str]) -> list[list[float]]:
    vectors = []
    for text in texts:
        vector = [0.0] * 32
        for word in re.findall(r"\w+", text.casefold()):
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % 32] += 1.0
        vectors.append(vector)
    return vectors


@pytest.fixture
def base(tmp_path: Path) -> KnowledgeBase:
    source = tmp_path / "rapor.txt"
    source.write_text(REPORT, encoding="utf-8")
    knowledge = KnowledgeBase(tmp_path / "knowledge")
    knowledge.add(source, "u_test")
    return knowledge


def small_chunks(base: KnowledgeBase) -> None:
    """One passage per paragraph, so leaving one out is visible."""
    manifest = base.manifest()
    chunking = manifest.chunking.model_copy(update={"size": 200, "overlap": 0})
    base._save(manifest.model_copy(update={"chunking": chunking}))


def test_a_scan_names_the_document_and_changes_nothing(base: KnowledgeBase) -> None:
    before = (base.folder / "knowledge.json").read_text("utf-8")
    report = base.scan(PROFILE)
    email = report.get("email")
    assert email.found == 2
    assert email.examples[0].field == "rapor.txt, p. 1"
    assert report.get("names").found == 1
    assert report.get("id_number").found == 1
    assert (base.folder / "knowledge.json").read_text("utf-8") == before


def test_masked_passages_are_what_gets_indexed(base: KnowledgeBase) -> None:
    small_chunks(base)
    plain = base.build_index(word_embedder, "test/words", "r1")
    base.set_masking(PROFILE)
    assert not base.is_current("test/words", "r1")  # masking makes it other knowledge

    info = base.build_index(word_embedder, "test/words", "r1")
    assert info.knowledge_version_id != plain.knowledge_version_id
    assert info.masking_profile == "Raporlar"
    assert info.masking_profile_sha256 == PROFILE.sha256()
    assert info.masked == {"email": 2, "names": 1}
    assert info.removed_passages == 1
    indexed = (base.folder / "index" / "chunks.jsonl").read_text("utf-8")
    for value in ("zeynep.ak@", "Zeynep Ak", "10000000146", "0532"):
        assert value not in indexed  # the phone number was in the passage left out
    assert "[ISIM] ([EMAIL_1])" in indexed
    assert "[EMAIL_1] adresine" in indexed  # the same address, the same stand-in
    assert "2,01 s" in indexed
    # Question writing and search read the same masked passages.
    assert all("Zeynep" not in c.text for c in base.chunks())
    assert len(base.chunks()) == len(base.raw_chunks()) - 1
    # The copy of the document stays as it was added.
    copies = [p for p in (base.folder / "documents").iterdir() if p.suffix == ".txt"]
    assert "zeynep.ak@" in copies[0].read_text("utf-8")


def test_masking_can_be_stopped_and_files_stay_as_before(base: KnowledgeBase) -> None:
    plain = base.build_index(word_embedder, "test/words", "r1")
    assert "masking" not in json.loads((base.folder / "knowledge.json").read_text("utf-8"))
    assert "masked" not in json.loads((base.folder / "index" / "index.json").read_text("utf-8"))
    base.set_masking(PROFILE.model_copy(update={"columns": ["instruction"]}))
    masking = base.masking()
    assert masking is not None
    assert masking.columns is None  # documents have no columns
    base.set_masking(None)
    assert base.is_current("test/words", "r1")
    assert base.index_info() == plain


def test_a_profile_that_leaves_out_everything_is_refused(base: KnowledgeBase) -> None:
    base.set_masking(
        MaskingProfile(name="Hepsi", rules=[Rule(detector="email", action="remove_row")])
    )
    with pytest.raises(TunehiveError) as caught:
        base.build_index(word_embedder, "test/words", "r1")
    assert caught.value.key == "knowledge.all_passages_removed"


class WordEmbedder:
    def __init__(self, *_args: object, **_kwargs: object) -> None:
        self.model_id = "test/words"
        self.revision = "r1"

    def __call__(self, texts: Sequence[str]) -> list[list[float]]:
        return word_embedder(texts)


def test_the_knowledge_commands_scan_and_mask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(embeddings, "TransformerEmbedder", WordEmbedder)
    project = tmp_path / "proj"
    opts = ["--project", str(project)]
    assert main(["init", str(project)]) == 0
    assert main(["assistant", "create", "Lab", *opts]) == 0
    report = tmp_path / "rapor.txt"
    report.write_text(REPORT, encoding="utf-8")
    assert main(["knowledge", "add", "lab", str(report), *opts]) == 0
    assert main(["privacy", "profile", "Raporlar", "--mask", "email,phone", *opts]) == 0
    capsys.readouterr()

    assert main(["knowledge", "scan", "lab", "--profile", "Raporlar", *opts]) == 0
    out = capsys.readouterr().out
    assert "email: 2 found in 1 passages -> mask" in out
    assert "rapor.txt, p. 1: …" in out

    assert main(["knowledge", "mask", "lab", "--profile", "Raporlar", *opts]) == 0
    assert "tunehive knowledge index lab" in capsys.readouterr().out
    assert main(["knowledge", "list", "lab", *opts]) == 0
    assert "masked with the profile 'Raporlar'" in capsys.readouterr().out
    assert main(["knowledge", "index", "lab", *opts]) == 0
    assert "Masked with 'Raporlar': email 2, phone 1" in capsys.readouterr().out

    assert main(["knowledge", "mask", "lab", "--off", *opts]) == 0
    assert "no longer masked" in capsys.readouterr().out
