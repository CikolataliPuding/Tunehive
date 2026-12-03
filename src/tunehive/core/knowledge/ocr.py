"""Reading text from scanned PDF pages (OCR), offline.

Pages are rendered with PDFium (``pypdfium2``, Apache-2.0/BSD-3) and read by Tesseract
(Apache-2.0), which runs as a separate program: it is never linked or bundled, and
Tunehive never downloads it. It is found through ``TUNEHIVE_TESSERACT`` (the program or
its folder), then on ``PATH``, then in its usual Windows install folders.

The languages default to Turkish plus English (``tur+eng``);
``TUNEHIVE_OCR_LANGUAGES`` overrides them, in Tesseract's ``a+b`` form.
"""

import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Protocol

from tunehive.core.errors import TunehiveError

log = logging.getLogger(__name__)

ENV_PROGRAM = "TUNEHIVE_TESSERACT"
ENV_LANGUAGES = "TUNEHIVE_OCR_LANGUAGES"
DEFAULT_LANGUAGES = "tur+eng"
RENDER_DPI = 300
MAX_PIXELS = 6000
"""The longest side of a rendered page, so a poster-sized page can't exhaust memory."""
PAGE_TIMEOUT_SECONDS = 300
_LANGUAGE = re.compile(r"^\w+(\+\w+)*$", re.ASCII)
WINDOWS_PROGRAM = "tesseract.exe"

Progress = Callable[[int, int], None]
"""``progress(done, total)``, called after each scanned page is read."""


class OcrEngine(Protocol):
    @property
    def description(self) -> str:
        """What read the pages, as recorded in the knowledge manifest."""
        ...

    @property
    def languages(self) -> str: ...

    def read_image(self, pgm: bytes) -> str:
        """The text of one grayscale page image (binary PGM)."""
        ...


def _windows_candidates() -> list[Path]:
    folders = [os.environ.get(name) for name in ("ProgramFiles", "ProgramFiles(x86)")]
    local = os.environ.get("LOCALAPPDATA")
    paths = [Path(f) / "Tesseract-OCR" / WINDOWS_PROGRAM for f in folders if f]
    if local:
        paths.append(Path(local) / "Programs" / "Tesseract-OCR" / WINDOWS_PROGRAM)
    return paths


def find_tesseract(env: Mapping[str, str] | None = None) -> Path | None:
    """Where the Tesseract program is, or None when it isn't installed.

    Raises when ``TUNEHIVE_TESSERACT`` is set but points to nothing, so a typo is not
    silently replaced by another copy.
    """
    env = os.environ if env is None else env
    configured = env.get(ENV_PROGRAM, "").strip().strip('"')
    if configured:
        path = Path(configured)
        if path.is_dir():
            path = path / (WINDOWS_PROGRAM if sys.platform == "win32" else "tesseract")
        if not path.is_file():
            raise TunehiveError("knowledge.ocr_not_found_at", path=configured)
        return path
    found = shutil.which("tesseract")
    if found:
        return Path(found)
    if sys.platform == "win32":
        return next((p for p in _windows_candidates() if p.is_file()), None)
    return None


def _run(args: list[str], timeout: float = 60) -> bytes:
    """Run Tesseract without a console window; its stdout, or ``OSError``."""
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        completed = subprocess.run(  # a fixed program and arguments, no shell
            args,
            capture_output=True,
            timeout=timeout,
            check=False,
            creationflags=flags,
        )
    except subprocess.TimeoutExpired as exc:
        raise OSError(f"{args[0]} timed out after {timeout} s") from exc
    if completed.returncode != 0:
        stderr = completed.stderr.decode("utf-8", "replace").strip()
        raise OSError(f"{args[0]} exited with {completed.returncode}: {stderr[-2000:]}")
    return completed.stdout


class TesseractEngine:
    """Tesseract, run once per page as a subprocess."""

    def __init__(self, program: Path, languages: str = DEFAULT_LANGUAGES) -> None:
        if not _LANGUAGE.match(languages):
            raise TunehiveError("knowledge.ocr_bad_languages", languages=languages)
        self.program = program
        self._languages = languages
        try:
            version = _run([str(program), "--version"]).decode("utf-8", "replace")
            listed = _run([str(program), "--list-langs"]).decode("utf-8", "replace")
        except OSError as exc:
            log.warning("Tesseract at %s does not run", program, exc_info=True)
            raise TunehiveError("knowledge.ocr_broken", path=str(program)) from exc
        first = version.strip().splitlines()[0] if version.strip() else "tesseract"
        self._description = first.strip()
        installed = {line.strip() for line in listed.splitlines()[1:] if line.strip()}
        missing = [lang for lang in languages.split("+") if lang not in installed]
        if missing:
            raise TunehiveError("knowledge.ocr_language_missing", languages=", ".join(missing))

    @property
    def description(self) -> str:
        return self._description

    @property
    def languages(self) -> str:
        return self._languages

    def read_image(self, pgm: bytes) -> str:
        # A temporary file rather than stdin: older Windows builds can't read stdin.
        with tempfile.TemporaryDirectory(prefix="tunehive-ocr-") as folder:
            image = Path(folder) / "page.pgm"
            image.write_bytes(pgm)
            output = _run(
                [str(self.program), str(image), "stdout", "-l", self._languages, "--psm", "3"],
                timeout=PAGE_TIMEOUT_SECONDS,
            )
        return output.decode("utf-8", "replace")


def default_engine(env: Mapping[str, str] | None = None) -> TesseractEngine | None:
    """Tesseract with the configured languages, or None when it isn't installed."""
    env = os.environ if env is None else env
    program = find_tesseract(env)
    if program is None:
        return None
    languages = env.get(ENV_LANGUAGES, "").strip() or DEFAULT_LANGUAGES
    return TesseractEngine(program, languages)


# --- PDF pages --------------------------------------------------------------------------


def blank_pages(path: Path, numbers: list[int]) -> set[int]:
    """Which of these (1-based) pages have nothing drawn on them at all."""
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(path)
    try:
        blank: set[int] = set()
        for number in numbers:
            page = pdf[number - 1]
            try:
                if next(iter(page.get_objects(max_depth=1)), None) is None:
                    blank.add(number)
            finally:
                page.close()
        return blank
    finally:
        pdf.close()


def render_page(pdf: Any, number: int) -> bytes:
    """Page ``number`` (1-based) of an open ``PdfDocument`` as a grayscale PGM image."""
    page = pdf[number - 1]
    try:
        width, height = page.get_size()
        scale = min(RENDER_DPI / 72, MAX_PIXELS / max(width, height, 1))
        bitmap = page.render(scale=scale, grayscale=True, may_draw_forms=True)
        try:
            return _pgm(bitmap.to_numpy())
        finally:
            bitmap.close()
    finally:
        page.close()


def _pgm(pixels: Any) -> bytes:
    """Binary PGM from a rendered page: gray (h, w), or PDFium's BGR(A) (h, w, 3|4)."""
    import numpy as np

    if pixels.ndim == 3:
        weights = np.array([0.114, 0.587, 0.299], dtype=np.float32)
        pixels = (pixels[:, :, :3].astype(np.float32) @ weights).clip(0, 255)
    gray = np.ascontiguousarray(pixels, dtype=np.uint8)
    height, width = gray.shape
    return f"P5\n{width} {height}\n255\n".encode("ascii") + gray.tobytes()


def ocr_pages(
    path: Path,
    numbers: list[int],
    engine: OcrEngine,
    progress: Progress | None = None,
) -> dict[int, str]:
    """The text of these (1-based) pages, read from their rendered images."""
    import pypdfium2 as pdfium

    texts: dict[int, str] = {}
    pdf = pdfium.PdfDocument(path)
    try:
        for done, number in enumerate(numbers, start=1):
            image = render_page(pdf, number)
            try:
                texts[number] = engine.read_image(image)
            except OSError as exc:
                log.warning("OCR failed on page %d of %s", number, path.name, exc_info=True)
                raise TunehiveError("knowledge.ocr_failed", name=path.name, page=number) from exc
            if progress is not None:
                progress(done, len(numbers))
    finally:
        pdf.close()
    return texts
