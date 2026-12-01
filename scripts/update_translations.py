"""Refresh Studio's translation files.

    uv run python scripts/update_translations.py           # update .ts and build .qm
    uv run python scripts/update_translations.py --check   # fail if strings are untranslated

``pyside6-lupdate`` collects every ``self.tr(...)`` and ``translate("Context", ...)``
from the Studio sources into ``translations/tunehive_<lang>.ts``, keeping existing
translations. Translate new entries there (by hand or with ``pyside6-linguist``), then
run this again: ``pyside6-lrelease`` compiles them into the ``.qm`` files Studio loads.
"""

import argparse
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDIO = ROOT / "src" / "tunehive" / "studio"
TRANSLATIONS = STUDIO / "translations"
LANGUAGES = ("tr",)


def tool(name: str) -> str:
    found = shutil.which(name, path=str(Path(sys.executable).parent))
    if found is None:
        raise SystemExit(f"{name} not found next to {sys.executable}")
    return found


def sources() -> list[str]:
    return [str(path) for path in sorted(STUDIO.glob("*.py"))]


def unfinished(ts_file: Path) -> list[str]:
    """Source texts that have no finished translation."""
    root = ET.parse(ts_file).getroot()
    missing = []
    for message in root.iter("message"):
        translation = message.find("translation")
        source = message.findtext("source", "")
        if translation is None or translation.get("type") == "unfinished":
            missing.append(source)
    return missing


def check() -> int:
    """Re-extract into a temporary copy and report untranslated strings."""
    failed = False
    for language in LANGUAGES:
        ts_file = TRANSLATIONS / f"tunehive_{language}.ts"
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / ts_file.name
            shutil.copy(ts_file, copy)
            subprocess.run(
                [tool("pyside6-lupdate"), *sources(), "-ts", str(copy)],
                check=True,
                capture_output=True,
            )
            missing = unfinished(copy)
        if missing:
            failed = True
            print(f"{ts_file.name}: {len(missing)} untranslated:")
            for source in missing:
                print(f"  {source!r}")
    return 1 if failed else 0


def update() -> int:
    TRANSLATIONS.mkdir(exist_ok=True)
    for language in LANGUAGES:
        ts_file = TRANSLATIONS / f"tunehive_{language}.ts"
        subprocess.run(
            [tool("pyside6-lupdate"), *sources(), "-no-obsolete", "-ts", str(ts_file)],
            check=True,
        )
        subprocess.run(
            [tool("pyside6-lrelease"), str(ts_file), "-qm", str(ts_file.with_suffix(".qm"))],
            check=True,
        )
        missing = unfinished(ts_file)
        if missing:
            print(f"{ts_file.name}: {len(missing)} strings still need a translation")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    sys.exit(check() if parser.parse_args().check else update())
