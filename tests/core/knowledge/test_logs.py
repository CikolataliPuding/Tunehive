"""Logs as knowledge: reading them line for line, splitting them into line ranges, and
citing those ranges.

The fixture logs are written by the tests, byte for byte: Windows line endings, colour
codes and NUL bytes would not survive a checkout with line-ending conversion.
"""

import hashlib
import json
import re
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import pytest

from tunehive.core.errors import TunehiveError
from tunehive.core.knowledge import documents
from tunehive.core.knowledge.base import (
    CHUNKS_FILE,
    INDEX,
    INDEX_FILE,
    MANIFEST,
    Hit,
    IndexInfo,
    KnowledgeBase,
    KnowledgeManifest,
    knowledge_version_id,
)
from tunehive.core.knowledge.chunking import (
    LOG_SEGMENT_LINES,
    Chunk,
    ChunkSettings,
    chunk_document,
    log_time,
    split_log,
)
from tunehive.core.knowledge.documents import (
    Document,
    Page,
    document_kind,
    document_suffix,
    read_document,
)
from tunehive.core.knowledge.retrieval import context_text, sources
from tunehive.protocol.serving import AnswerSource

# A Turkish firewall log as a Windows tool writes it: cp1254, CRLF, colours, a NUL byte.
TURKISH_LOG = (
    "05.12.2026 14:03:22 \x1b[32mBİLGİ\x1b[0m Oturum açıldı: kullanıcı=ayşe kaynak=10.0.0.7\r\n"
    "05.12.2026 14:03:25 \x1b[1;31mHATA\x1b[0m Parola yanlış: kullanıcı=şükrü\x00\r\n"
    "\r\n"
    "05.12.2026 14:03:27 UYARI Çok sayıda başarısız giriş: kaynak=203.0.113.9\r\n"
)

ENGLISH_LOG = """2026-12-05T09:00:01Z INFO sshd: Accepted publickey for deploy from 10.0.0.5
2026-12-05T09:00:07Z INFO sshd: session opened for user deploy
2026-12-05T09:01:12Z WARN sshd: Failed password for root from 198.51.100.23
2026-12-05T09:01:14Z WARN sshd: Failed password for root from 198.51.100.23
2026-12-05T11:45:00Z INFO cron: backup job started
2026-12-05T11:52:40Z ERROR cron: backup job failed: disk full on /var
"""


def word_embedder(texts: Sequence[str]) -> list[list[float]]:
    vectors = []
    for text in texts:
        vector = [0.0] * 64
        for word in re.findall(r"\w+", text.casefold()):
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % 64] += 1.0
        vectors.append(vector)
    return vectors


def log_document(text: str, name: str = "app.log") -> Document:
    return Document(name=name, sha256="a" * 64, kind="log", pages=[Page(number=1, text=text)])


# --- which files are logs ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("auth.log", "log"),
        ("SERVICE.LOG", "log"),
        ("worker.out", "log"),
        ("worker.err", "log"),
        ("events.jsonl", "log"),
        ("events.ndjson", "log"),
        ("app.log.1", "log"),
        ("app.log.12", "log"),
        ("app.log.2026-12-05", "log"),
        ("events.jsonl.3", "log"),
        ("notes.txt", "text"),
        ("report.pdf", "pdf"),
        ("app.log.gz", None),
        ("notes.txt.1", None),
        ("v1.2", None),
        ("README", None),
    ],
)
def test_which_files_are_logs(name: str, kind: str | None) -> None:
    assert document_kind(name) == kind


def test_a_rotated_log_is_kept_as_a_log() -> None:
    assert document_suffix("app.log.1") == ".log"
    assert document_suffix("events.JSONL.2") == ".jsonl"
    assert document_suffix("auth.log") == ".log"
    assert document_suffix("kilavuz.pdf") == ".pdf"


# --- reading -------------------------------------------------------------------------------


def test_a_turkish_windows_log_keeps_its_lines(tmp_path: Path) -> None:
    path = tmp_path / "guvenlik-duvari.log"
    path.write_bytes(TURKISH_LOG.encode("cp1254"))
    document = read_document(path)
    lines = document.pages[0].text.split("\n")
    assert document.kind == "log"
    assert len(lines) == 4  # the blank line stays, so line numbers don't move
    assert lines[0] == ("05.12.2026 14:03:22 BİLGİ Oturum açıldı: kullanıcı=ayşe kaynak=10.0.0.7")
    assert lines[1].endswith("HATA Parola yanlış: kullanıcı=şükrü")
    assert lines[2] == ""
    assert "\x1b" not in document.pages[0].text
    assert "\r" not in document.pages[0].text


def test_utf8_logs_and_utf16_logs_from_powershell(tmp_path: Path) -> None:
    utf8 = tmp_path / "app.log.1"
    utf8.write_bytes(ENGLISH_LOG.encode("utf-8"))
    powershell = tmp_path / "cikti.out"
    powershell.write_bytes(TURKISH_LOG.encode("utf-16"))  # with a byte order mark
    assert read_document(utf8).pages[0].text == ENGLISH_LOG.rstrip("\n")
    assert "kullanıcı=şükrü" in read_document(powershell).pages[0].text


def test_json_lines_logs_are_read_as_text_lines(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    events = [{"ts": "2026-12-05T10:00:00Z", "event": "login", "user": "ayşe"}] * 3
    path.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in events), "utf-8")
    text = read_document(path).pages[0].text
    assert text.count("\n") == 2
    assert '"user": "ayşe"' in text


def test_very_large_logs_are_refused_with_a_clear_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(documents, "MAX_LOG_BYTES", 1024 * 1024)
    path = tmp_path / "huge.log"
    path.write_bytes(b"x" * (1024 * 1024 + 1))
    with pytest.raises(TunehiveError) as raised:
        read_document(path)
    assert raised.value.key == "knowledge.log_too_large"
    assert "1 MB" in raised.value.message


def test_an_empty_log_says_so(tmp_path: Path) -> None:
    path = tmp_path / "bos.log"
    path.write_bytes(b"\x1b[0m\r\n\r\n")
    with pytest.raises(TunehiveError) as raised:
        read_document(path)
    assert raised.value.key == "knowledge.empty"


# --- time stamps ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("line", "moment"),
    [
        ("2026-12-05T14:03:22Z INFO x", datetime(2026, 12, 5, 14, 3, 22)),
        ('{"ts": "2026-12-05 14:03:22", "event": "login"}', datetime(2026, 12, 5, 14, 3, 22)),
        ("05.12.2026 14:03:22 BİLGİ", datetime(2026, 12, 5, 14, 3, 22)),
        ('10.0.0.7 - - [05/Dec/2026:14:03:22 +0300] "GET /"', datetime(2026, 12, 5, 14, 3, 22)),
        ("Dec  5 14:03:22 host sshd[1]: x", datetime(2000, 12, 5, 14, 3, 22)),
        ("31.02.2026 10:00:00 not a date", None),
        ("no time stamp here", None),
    ],
)
def test_time_stamps(line: str, moment: datetime | None) -> None:
    assert log_time(line) == moment


# --- splitting -----------------------------------------------------------------------------


def test_passages_are_whole_lines_with_their_line_range() -> None:
    lines = [f"2026-12-05T10:00:{i:02d}Z INFO request {i} served in {i} ms" for i in range(60)]
    segments = split_log("\n".join(lines), ChunkSettings(size=400, overlap=0))
    assert len(segments) > 1
    for segment in segments:
        assert segment.text.split("\n") == lines[segment.first - 1 : segment.last]
        assert len(segment.text) <= 400
    assert [s.first for s in segments[1:]] == [s.last + 1 for s in segments[:-1]]
    assert segments[-1].last == 60


def test_blank_lines_are_counted_but_left_out() -> None:
    segments = split_log("first\n\n\nfourth", ChunkSettings(overlap=0))
    assert [(s.first, s.last, s.text) for s in segments] == [(1, 4, "first\nfourth")]


def test_a_passage_has_at_most_so_many_lines() -> None:
    segments = split_log("\n".join("x" for _ in range(100)), ChunkSettings(overlap=0))
    assert max(s.last - s.first + 1 for s in segments) == LOG_SEGMENT_LINES


def test_a_quiet_period_starts_a_new_passage() -> None:
    segments = split_log(ENGLISH_LOG, ChunkSettings())
    assert [(s.first, s.last) for s in segments] == [(1, 4), (5, 6)]


def test_the_last_lines_are_repeated_in_the_next_passage() -> None:
    lines = [f"line {i} " + "y" * 60 for i in range(1, 31)]
    segments = split_log("\n".join(lines), ChunkSettings(size=400, overlap=150))
    assert segments[1].first <= segments[0].last
    assert segments[1].text.startswith(lines[segments[1].first - 1])


def test_an_overlap_larger_than_a_passage_still_ends() -> None:
    lines = ["z" * 150 for _ in range(20)]
    segments = split_log("\n".join(lines), ChunkSettings(size=200, overlap=1000))
    assert segments[-1].last == 20
    assert len(segments) < 40


def test_a_line_longer_than_a_passage_is_split_and_cites_that_line() -> None:
    long_line = " ".join(f"alan{i}=deger{i}" for i in range(200))
    segments = split_log(f"short one\n{long_line}\nshort two", ChunkSettings(size=300, overlap=0))
    middle = [s for s in segments if s.first == 2]
    assert len(middle) > 1
    assert all(s.last == 2 for s in middle)
    assert " ".join(s.text for s in middle) == long_line


def test_log_chunks_cite_lines_and_have_no_heading() -> None:
    chunks = chunk_document(log_document(ENGLISH_LOG))
    assert [c.lines for c in chunks] == [(1, 4), (5, 6)]
    assert {c.heading for c in chunks} == {""}
    assert chunks[0].location == "lines 1-4"
    assert len({c.chunk_id for c in chunks}) == 2


def test_other_documents_still_cite_pages() -> None:
    document = Document(
        name="k.txt", sha256="b" * 64, kind="text", pages=[Page(number=1, text="Basınç 10 bar.")]
    )
    chunk = chunk_document(document)[0]
    assert chunk.lines is None
    assert chunk.location == "p. 1"


# --- citing --------------------------------------------------------------------------------


def _log_chunk(lines: tuple[int, int]) -> Chunk:
    return Chunk(
        chunk_id="c",
        document_sha256="a",
        document_name="auth.log",
        page=1,
        text="Failed password for root",
        lines=lines,
    )


def test_the_prompt_and_the_sources_cite_line_ranges() -> None:
    hits = [Hit(chunk=_log_chunk((120, 180)), score=0.5), Hit(chunk=_log_chunk((7, 7)), score=0.4)]
    text = context_text(hits)
    assert "[1] (auth.log, lines 120-180)\nFailed password" in text
    assert "[2] (auth.log, line 7)\n" in text
    found = sources(hits)
    assert found[0].lines == (120, 180)
    answer = AnswerSource.model_validate(found[0].model_dump())
    assert json.loads(answer.model_dump_json())["lines"] == [120, 180]


def test_sources_of_older_servers_still_read() -> None:
    old = AnswerSource.model_validate({"number": 1, "document": "k.pdf", "page": 3, "score": 0.5})
    assert old.lines is None


# --- the knowledge base --------------------------------------------------------------------


def test_logs_are_added_indexed_and_found_by_line(tmp_path: Path) -> None:
    rotated = tmp_path / "auth.log.1"
    rotated.write_bytes(ENGLISH_LOG.replace("\n", "\r\n").encode("utf-8"))
    base = KnowledgeBase(tmp_path / "knowledge")
    entry, new = base.add(rotated, "u_test")
    assert new
    assert (entry.kind, entry.file) == ("log", f"{entry.sha256}.log")
    base.build_index(word_embedder, "words", None)
    hits = base.open_index().search(word_embedder(["backup job failed disk full"])[0], k=1)
    assert hits[0].chunk.document_name == "auth.log.1"
    assert hits[0].chunk.lines == (5, 6)


def test_without_logs_the_index_and_knowledge_version_are_as_before(tmp_path: Path) -> None:
    manual = tmp_path / "kilavuz.txt"
    manual.write_text("Yağ filtresi 2000 saatte değiştirilir.", encoding="utf-8")
    base = KnowledgeBase(tmp_path / "knowledge")
    entry, _ = base.add(manual, "u_test")
    info = base.build_index(word_embedder, "words", None)
    before = knowledge_version_id([entry.sha256], ChunkSettings(), "words", None)
    assert info.knowledge_version_id == before
    assert info.chunking_id == "paragraphs-v3"
    line = (base.folder / INDEX / CHUNKS_FILE).read_text(encoding="utf-8").splitlines()[0]
    assert "lines" not in json.loads(line)  # older versions of Tunehive can still read it


def test_a_log_added_as_text_is_split_as_a_log_at_the_next_indexing(tmp_path: Path) -> None:
    log = tmp_path / "auth.log"
    log.write_text(ENGLISH_LOG, encoding="utf-8")
    base = KnowledgeBase(tmp_path / "knowledge")
    entry, _ = base.add(log, "u_test")
    base.build_index(word_embedder, "words", None)
    # As it was before logs were read as logs: kind "text", an index built without them.
    manifest = base.manifest()
    old_entry = entry.model_copy(update={"kind": "text"})
    (base.folder / MANIFEST).write_text(
        manifest.model_copy(update={"documents": [old_entry]}).model_dump_json(), "utf-8"
    )
    info_path = base.folder / INDEX / INDEX_FILE
    info = IndexInfo.model_validate_json(info_path.read_text(encoding="utf-8"))
    old_id = knowledge_version_id([entry.sha256], ChunkSettings(), "words", None)
    info_path.write_text(info.model_copy(update={"knowledge_version_id": old_id}).model_dump_json())

    assert not base.is_current("words", None)  # Studio asks to index again
    info = base.build_index(word_embedder, "words", None)
    assert base.is_current("words", None)
    assert info.chunking_id == "paragraphs-v3+log-lines-v1"
    assert (
        KnowledgeManifest.model_validate_json((base.folder / MANIFEST).read_text(encoding="utf-8"))
        .documents[0]
        .kind
        == "log"
    )
