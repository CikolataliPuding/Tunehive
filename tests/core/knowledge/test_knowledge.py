"""Documents, chunks, the search index and the knowledge version."""

import hashlib
import re
from collections.abc import Sequence
from pathlib import Path

import pytest

from tunehive.core.errors import TunehiveError
from tunehive.core.knowledge.base import KnowledgeBase, knowledge_version_id
from tunehive.core.knowledge.chunking import ChunkSettings, chunk_document, split_text
from tunehive.core.knowledge.documents import Document, Page, clean_text, read_document

MANUAL = """Kompresör bakım kılavuzu

Hava filtresi her 500 çalışma saatinde temizlenmeli, 2000 saatte değiştirilmelidir.

Yağ filtresi 2000 saatte bir değiştirilir. Yağ seviyesi her gün kontrol edilir.

Emniyet valfi ayda bir test edilir; basınç 10 bar'ı geçmemelidir."""


def word_embedder(texts: Sequence[str]) -> list[list[float]]:
    """A tiny, deterministic bag-of-words embedding: enough to test ranking."""
    vectors = []
    for text in texts:
        vector = [0.0] * 64
        for word in re.findall(r"\w+", text.casefold()):
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % 64] += 1.0
        vectors.append(vector)
    return vectors


# --- reading documents ------------------------------------------------------------------


def test_text_files_in_utf8_and_turkish_windows_encoding(tmp_path: Path) -> None:
    utf8 = tmp_path / "kilavuz.md"
    utf8.write_text(MANUAL, encoding="utf-8")
    assert "Kompresör" in read_document(utf8).pages[0].text
    legacy = tmp_path / "eski.txt"
    legacy.write_bytes("Basınç göstergesi değiştirilmeli.".encode("cp1254"))
    assert read_document(legacy).pages[0].text == "Basınç göstergesi değiştirilmeli."


def test_word_documents_with_tables(tmp_path: Path) -> None:
    import docx

    document = docx.Document()
    document.add_paragraph("Bakım tablosu")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text = "Parça", "Aralık"
    table.cell(1, 0).text, table.cell(1, 1).text = "Yağ filtresi", "2000 saat"
    path = tmp_path / "tablo.docx"
    document.save(str(path))
    text = read_document(path).pages[0].text
    assert "Bakım tablosu" in text
    assert "Yağ filtresi | 2000 saat" in text


def test_pdfs_page_by_page(tmp_path: Path) -> None:
    path = tmp_path / "manual.pdf"
    path.write_bytes(_pdf_with_pages(["Oil filter every 2000 hours.", "Check the belt weekly."]))
    document = read_document(path)
    assert document.kind == "pdf"
    assert [p.number for p in document.pages] == [1, 2]
    assert "2000 hours" in document.pages[0].text
    assert "belt" in document.pages[1].text


def test_unreadable_documents_say_why(tmp_path: Path) -> None:
    from pypdf import PdfWriter

    blank = tmp_path / "scanned.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.write(blank)
    locked = tmp_path / "locked.pdf"
    writer.encrypt("secret")
    writer.write(locked)
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"%PDF-1.4 not really")
    sheet = tmp_path / "data.xlsx"
    sheet.write_bytes(b"x")
    empty = tmp_path / "empty.txt"
    empty.write_text("   \n\n", encoding="utf-8")
    cases = {
        blank: "knowledge.no_text_pdf",
        locked: "knowledge.encrypted_pdf",
        broken: "knowledge.unreadable",
        sheet: "knowledge.unsupported_format",
        empty: "knowledge.empty",
        tmp_path / "missing.txt": "knowledge.file_not_found",
    }
    for path, key in cases.items():
        with pytest.raises(TunehiveError) as info:
            read_document(path)
        assert info.value.key == key, path.name


def test_clean_text_keeps_paragraphs() -> None:
    assert clean_text("a\r\n\r\n\r\n\x00b\t c  \n") == "a\n\nb\t c"


# --- chunks -----------------------------------------------------------------------------


def test_chunks_follow_paragraphs_and_remember_their_page() -> None:
    document = Document(
        name="kilavuz.pdf",
        sha256="a" * 64,
        kind="pdf",
        pages=[Page(number=1, text=MANUAL), Page(number=2, text="İkinci sayfa.")],
    )
    settings = ChunkSettings(size=200, overlap=40)
    chunks = chunk_document(document, settings)
    assert [c.page for c in chunks][-1] == 2
    assert all(len(c.text) <= settings.size + settings.overlap + 2 for c in chunks)
    assert chunks == chunk_document(document, settings)  # deterministic
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    assert any("Emniyet valfi" in c.text for c in chunks)


def test_long_paragraphs_are_split_at_sentences() -> None:
    sentence = "Bu cümle bakım hakkında bir bilgi verir. "
    parts = split_text(sentence * 60, ChunkSettings(size=300, overlap=0))
    assert len(parts) > 5
    assert all(len(p) <= 300 for p in parts)
    assert all(p.endswith(".") for p in parts[:-1])


# --- the knowledge base -----------------------------------------------------------------


def test_documents_are_added_once_and_removed(tmp_path: Path) -> None:
    source = tmp_path / "kilavuz.md"
    source.write_text(MANUAL, encoding="utf-8")
    base = KnowledgeBase(tmp_path / "knowledge")
    entry, new = base.add(source, actor="u_1")
    assert new and entry.chunks >= 1 and entry.name == "kilavuz.md"
    again, new_again = base.add(source, actor="u_1")
    assert not new_again and again.sha256 == entry.sha256
    assert (tmp_path / "knowledge" / "documents" / entry.file).is_file()
    source.unlink()  # the base keeps its own copy
    assert base.chunks()[0].document_name == "kilavuz.md"
    removed = base.remove(entry.sha256[:8])
    assert removed.name == "kilavuz.md" and base.documents() == []
    with pytest.raises(TunehiveError):
        base.remove("abc")  # too short to be sure which document is meant


def test_search_finds_the_passage_that_answers(tmp_path: Path) -> None:
    first = tmp_path / "kilavuz.md"
    first.write_text(MANUAL, encoding="utf-8")
    other = tmp_path / "ik.txt"
    other.write_text("Yıllık izin talepleri insan kaynaklarına yapılır.", encoding="utf-8")
    base = KnowledgeBase(tmp_path / "knowledge")
    base.add(first, "u_1")
    base.add(other, "u_1")
    assert not base.is_current("words", None)
    info = base.build_index(word_embedder, "words", None)
    assert (info.documents, info.dimensions) == (2, 64)
    assert base.is_current("words", None)
    index = base.open_index()
    hits = index.search(word_embedder(["izin talepleri nereye yapılır"])[0], k=2)
    assert hits[0].chunk.document_name == "ik.txt"
    hits = index.search(word_embedder(["emniyet valfi ne zaman test edilir"])[0], k=1)
    assert "Emniyet valfi" in hits[0].chunk.text
    assert index.search([0.0] * 64) == []


def test_the_knowledge_version_follows_documents_settings_and_model(tmp_path: Path) -> None:
    settings = ChunkSettings()
    base_id = knowledge_version_id(["b", "a"], settings, "m", "r1")
    assert base_id == knowledge_version_id(["a", "b"], settings, "m", "r1")  # order-free
    assert base_id != knowledge_version_id(["a"], settings, "m", "r1")
    assert base_id != knowledge_version_id(["a", "b"], ChunkSettings(size=500), "m", "r1")
    assert base_id != knowledge_version_id(["a", "b"], settings, "m", "r2")

    source = tmp_path / "a.txt"
    source.write_text("Basınç 10 bar.", encoding="utf-8")
    base = KnowledgeBase(tmp_path / "knowledge")
    base.add(source, "u_1")
    base.build_index(word_embedder, "words", None)
    more = tmp_path / "b.txt"
    more.write_text("Yağ 2000 saatte değişir.", encoding="utf-8")
    base.add(more, "u_1")
    assert not base.is_current("words", None)  # a new document: index again


def test_an_index_needs_documents_and_matching_files(tmp_path: Path) -> None:
    base = KnowledgeBase(tmp_path / "knowledge")
    with pytest.raises(TunehiveError) as empty:
        base.build_index(word_embedder, "words", None)
    assert empty.value.key == "knowledge.no_documents"
    with pytest.raises(TunehiveError) as missing:
        base.open_index()
    assert missing.value.key == "knowledge.no_index"
    source = tmp_path / "a.txt"
    source.write_text("Basınç 10 bar.", encoding="utf-8")
    base.add(source, "u_1")
    base.build_index(word_embedder, "words", None)
    (tmp_path / "knowledge" / "index" / "chunks.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(TunehiveError) as damaged:
        base.open_index()
    assert damaged.value.key == "knowledge.index_damaged"


def _pdf_with_pages(texts: list[str]) -> bytes:
    """A minimal valid PDF with one line of Helvetica text per page."""
    objects: list[bytes] = []
    page_ids = [3 + 2 * i for i in range(len(texts))]
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    kids = " ".join(f"{i} 0 R" for i in page_ids)
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(texts)} >>".encode())
    font_id = 3 + 2 * len(texts)
    for index, text in enumerate(texts):
        content_id = page_ids[index] + 1
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents {content_id} 0 R "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> >>".encode()
        )
        stream = f"BT /F1 12 Tf 20 100 Td ({text}) Tj ET".encode()
        objects.append(
            b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream"
        )
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    )
    return bytes(out)


def test_the_overlap_starts_at_a_sentence() -> None:
    text = (
        "Galata Kulesi 1348 yılında Cenevizliler tarafından yapılmıştır. "
        "Osmanlı döneminde yangın gözetleme kulesi olarak kullanılmıştır.\n\n"
        "Selimiye Camii Edirne'dedir ve 1575 yılında tamamlanmıştır. Mimar Sinan bu yapıyı "
        "ustalık eseri olarak nitelendirmiştir."
    )
    first, second = split_text(text, ChunkSettings(size=200, overlap=80))
    assert second.startswith("Osmanlı döneminde")  # a whole sentence, not its middle
    assert second.endswith("nitelendirmiştir.")
    assert "Cenevizliler" in first


def test_indexing_updates_passage_counts(tmp_path: Path) -> None:
    source = tmp_path / "a.txt"
    source.write_text(MANUAL, encoding="utf-8")
    base = KnowledgeBase(tmp_path / "knowledge")
    base.add(source, "u_1")
    manifest = base.manifest()
    stale = manifest.documents[0].model_copy(update={"chunks": 99})
    base._save(manifest.model_copy(update={"documents": [stale]}))
    info = base.build_index(word_embedder, "words", None)
    assert base.documents()[0].chunks == info.chunks
