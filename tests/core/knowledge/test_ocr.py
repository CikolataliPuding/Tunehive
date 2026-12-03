"""Scanned PDF pages read with OCR: which pages, page numbers, the manifest, and the
plain-language messages when Tesseract is missing."""

import shutil
import zlib
from pathlib import Path

import pytest

from tunehive.core.errors import MESSAGES, TunehiveError
from tunehive.core.knowledge import ocr
from tunehive.core.knowledge.base import KnowledgeBase
from tunehive.core.knowledge.documents import read_document

SCANNED_TEXT = ["Yağ filtresi 2000 saatte", "değiştirilir. Basınç 10 bar."]


class FakeEngine:
    """Answers every page image with a fixed text, and counts the pages it read."""

    description = "fake 1.0"
    languages = "tur+eng"

    def __init__(self, text: str = "Taranmış sayfa: yağ filtresi.") -> None:
        self.text = text
        self.calls = 0

    def read_image(self, pgm: bytes) -> str:
        assert pgm.startswith(b"P5\n")
        self.calls += 1
        return self.text + "\x0c"


@pytest.fixture
def no_tesseract(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ocr.ENV_PROGRAM, raising=False)
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    monkeypatch.setattr(ocr, "_windows_candidates", list)


# --- PDFs for the tests -----------------------------------------------------------------

FONT_FILES = [
    Path("C:/Windows/Fonts/arial.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
]


def text_line_image(
    lines: list[str], width: int = 1800, height: int = 420
) -> tuple[bytes, int, int]:
    """Black text on white, as 8-bit gray pixels, drawn by Qt with a system sans font
    (blank when there is none)."""
    from PySide6.QtCore import QRect, Qt
    from PySide6.QtGui import QFont, QFontDatabase, QImage, QPainter
    from PySide6.QtWidgets import QApplication

    # A QApplication, not a QGuiApplication: Studio tests later reuse this instance.
    _app = QApplication.instance() or QApplication([])
    # The offscreen platform (tests) may see no fonts at all: load one by its file.
    font_file = next((f for f in FONT_FILES if f.is_file()), None)
    family = "Sans"
    if font_file is not None:
        loaded = QFontDatabase.addApplicationFont(str(font_file))
        family = next(iter(QFontDatabase.applicationFontFamilies(loaded)), family)
    image = QImage(width, height, QImage.Format.Format_Grayscale8)
    image.fill(255)
    painter = QPainter(image)
    font = QFont(family)
    font.setPixelSize(64)
    painter.setFont(font)
    painter.setPen(Qt.GlobalColor.black)
    painter.drawText(QRect(60, 40, width - 120, height - 80), 0, "\n".join(lines))
    painter.end()
    stride = image.bytesPerLine()
    raw = bytes(image.constBits())
    pixels = b"".join(raw[y * stride : y * stride + width] for y in range(height))
    return pixels, width, height


def build_pdf(
    pages: list[str | bytes | None], image: tuple[bytes, int, int] | None = None
) -> bytes:
    """A PDF whose pages are text (str), the scanned image (bytes marker), or blank (None)."""
    objects: list[bytes] = [b"", b""]  # catalog and page tree, filled in last
    page_ids: list[int] = []

    def add(obj: bytes) -> int:
        objects.append(obj)
        return len(objects)

    font_id = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    image_id = None
    if image is not None:
        pixels, width, height = image
        data = zlib.compress(pixels)
        image_id = add(
            f"<< /Type /XObject /Subtype /Image /Width {width} /Height {height} "
            f"/ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode "
            f"/Length {len(data)} >>\nstream\n".encode()
            + data
            + b"\nendstream"
        )
    for content in pages:
        size = "[0 0 300 200]"
        if content is None:
            stream = b""
            resources = "<< >>"
        elif isinstance(content, str):
            stream = f"BT /F1 12 Tf 20 100 Td ({content}) Tj ET".encode()
            resources = f"<< /Font << /F1 {font_id} 0 R >> >>"
        else:
            assert image is not None
            assert image_id is not None
            _, width, height = image
            # Scanned at 300 dpi: the page is the image's size in points.
            w, h = width * 72 / 300, height * 72 / 300
            size = f"[0 0 {w:.2f} {h:.2f}]"
            stream = f"q {w:.2f} 0 0 {h:.2f} 0 0 cm /Im1 Do Q".encode()
            resources = f"<< /XObject << /Im1 {image_id} 0 R >> >>"
        content_id = add(
            b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream"
        )
        page_ids.append(
            add(
                f"<< /Type /Page /Parent 2 0 R /MediaBox {size} /Contents {content_id} 0 R "
                f"/Resources {resources} >>".encode()
            )
        )
    objects[0] = b"<< /Type /Catalog /Pages 2 0 R >>"
    kids = " ".join(f"{i} 0 R" for i in page_ids)
    objects[1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode()
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    )
    return bytes(out)


def mixed_pdf(tmp_path: Path) -> Path:
    """Page 1 has text, page 2 is a scanned image, page 3 is blank."""
    path = tmp_path / "kilavuz.pdf"
    path.write_bytes(
        build_pdf(["Oil filter every 2000 hours.", b"scan", None], text_line_image(SCANNED_TEXT))
    )
    return path


# --- which pages are read, and how it is recorded ---------------------------------------


def test_only_scanned_pages_are_read_and_keep_their_numbers(tmp_path: Path) -> None:
    engine = FakeEngine()
    seen: list[tuple[int, int]] = []
    document = read_document(
        mixed_pdf(tmp_path), engine, lambda done, total: seen.append((done, total))
    )
    assert engine.calls == 1
    assert [p.number for p in document.pages] == [1, 2, 3]
    assert "2000 hours" in document.pages[0].text
    assert document.pages[1].text == "Taranmış sayfa: yağ filtresi."  # form feed cleaned
    assert document.pages[2].text == ""
    assert document.ocr is not None
    assert document.ocr.pages == [2]
    assert document.ocr.engine == "fake 1.0"
    assert document.ocr.languages == "tur+eng"
    assert seen == [(1, 1)]


def test_text_pdfs_never_need_ocr(tmp_path: Path, no_tesseract: None) -> None:
    path = tmp_path / "text.pdf"
    path.write_bytes(build_pdf(["Check the belt weekly.", None]))
    document = read_document(path)
    assert document.ocr is None


def test_the_manifest_records_ocr_and_indexing_does_not_repeat_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = FakeEngine()
    base = KnowledgeBase(tmp_path / "knowledge")
    entry, new = base.add(mixed_pdf(tmp_path), "u_1", ocr=engine)
    assert new
    assert entry.ocr is not None
    assert entry.ocr.pages == [2]
    assert entry.pages == 3
    reopened = KnowledgeBase(tmp_path / "knowledge").documents()[0]
    assert reopened.ocr == entry.ocr

    # Chunks come from the saved text: no OCR engine is needed (or used) again.
    monkeypatch.setattr(ocr, "default_engine", lambda: pytest.fail("OCR ran again"))
    chunks = base.chunks()
    assert any(c.page == 2 and "Taranmış" in c.text for c in chunks)
    assert engine.calls == 1

    # Adding the same file again doesn't read it again either.
    again, new = base.add(mixed_pdf(tmp_path), "u_1", ocr=engine)
    assert not new
    assert again == entry
    assert engine.calls == 1

    base.remove(entry.sha256)
    assert list((tmp_path / "knowledge" / "documents").iterdir()) == []


# --- when Tesseract is missing or misconfigured -----------------------------------------


def test_missing_tesseract_says_how_to_install_it(tmp_path: Path, no_tesseract: None) -> None:
    base = KnowledgeBase(tmp_path / "knowledge")
    scanned = mixed_pdf(tmp_path)
    with pytest.raises(TunehiveError) as info:
        base.add(scanned, "u_1")
    assert info.value.key == "knowledge.ocr_missing"
    message = info.value.message
    for needed in ("kilavuz.pdf", "Tesseract", "tesseract-ocr-tur", "TUNEHIVE_TESSERACT"):
        assert needed in message
    assert base.documents() == []


def test_a_wrong_tesseract_path_is_named(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    missing = tmp_path / "nowhere" / "tesseract.exe"
    monkeypatch.setenv(ocr.ENV_PROGRAM, str(missing))
    scanned = mixed_pdf(tmp_path)
    with pytest.raises(TunehiveError) as info:
        read_document(scanned)
    assert info.value.key == "knowledge.ocr_not_found_at"
    assert str(missing) in info.value.message


def test_missing_turkish_data_is_named(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    outputs = {
        "--version": b"tesseract 5.4.0\n leptonica-1.84.1\n",
        "--list-langs": b'List of available languages in "/usr/share/tessdata/" (2):\neng\nosd\n',
    }
    monkeypatch.setattr(ocr, "_run", lambda args, timeout=60: outputs[args[1]])
    with pytest.raises(TunehiveError) as info:
        ocr.TesseractEngine(tmp_path / "tesseract")
    assert info.value.key == "knowledge.ocr_language_missing"
    assert info.value.params == {"languages": "tur"}

    outputs["--list-langs"] += b"tur\n"
    engine = ocr.TesseractEngine(tmp_path / "tesseract")
    assert engine.description == "tesseract 5.4.0"
    assert engine.languages == "tur+eng"


def test_tesseract_that_does_not_start_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(args: list[str], timeout: float = 60) -> bytes:
        raise OSError("no")

    monkeypatch.setattr(ocr, "_run", broken)
    with pytest.raises(TunehiveError) as info:
        ocr.TesseractEngine(tmp_path / "tesseract")
    assert info.value.key == "knowledge.ocr_broken"


def test_languages_are_checked_before_they_reach_the_command_line(tmp_path: Path) -> None:
    with pytest.raises(TunehiveError) as info:
        ocr.TesseractEngine(tmp_path / "tesseract", "tur; rm -rf /")
    assert info.value.key == "knowledge.ocr_bad_languages"


def test_ocr_messages_are_translatable_keys() -> None:
    for key in (
        "knowledge.ocr_missing",
        "knowledge.ocr_not_found_at",
        "knowledge.ocr_broken",
        "knowledge.ocr_language_missing",
        "knowledge.ocr_bad_languages",
        "knowledge.ocr_failed",
    ):
        assert key in MESSAGES


# --- the real thing ---------------------------------------------------------------------


def _installed_tesseract() -> ocr.TesseractEngine | None:
    try:
        return ocr.default_engine()
    except TunehiveError:
        return None


def test_tesseract_reads_a_scanned_turkish_page(tmp_path: Path) -> None:
    engine = _installed_tesseract()
    if engine is None:
        pytest.skip("Tesseract with Turkish language data is not installed")
    if not any(f.is_file() for f in FONT_FILES):
        pytest.skip("No font to draw the scanned page with")
    document = read_document(mixed_pdf(tmp_path), engine)
    assert document.ocr is not None
    assert document.ocr.pages == [2]
    assert document.ocr.engine.startswith("tesseract")
    text = document.pages[1].text.casefold()
    for word in ("yağ", "filtresi", "2000", "değiştirilir", "basınç"):
        assert word in text, (word, text)
