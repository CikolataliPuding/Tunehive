"""Refresh Studio's translation files.

    uv run python scripts/update_translations.py           # update the .ts files
    uv run python scripts/update_translations.py --check   # fail if strings are untranslated
    uv run python scripts/update_translations.py --sync-core  # after changing core messages
                                                              # or task templates

``pyside6-lupdate`` collects every ``self.tr(...)`` and ``translate("Context", ...)``
from the Studio sources into ``translations/tunehive_<lang>.ts``, keeping existing
translations. Translate new entries there (by hand or with ``pyside6-linguist``) and run
``--check``. Studio compiles the ``.ts`` files itself (``tunehive.studio.i18n``), so no
binary ``.qm`` file is kept in the repository.

The ``.ts`` files carry no source locations (``-locations none``): with line numbers,
any edit to a Studio file changed hundreds of entries and parallel branches conflicted
in this file even when they added no strings.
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
CORE_MESSAGES_FILE = STUDIO / "core_messages.py"
TEMPLATE_TEXTS_FILE = STUDIO / "template_texts.py"


def tool(name: str) -> str:
    found = shutil.which(name, path=str(Path(sys.executable).parent))
    if found is None:
        raise SystemExit(f"{name} not found next to {sys.executable}")
    return found


LUPDATE_OPTIONS = ("-locations", "none")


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


def sync_core() -> int:
    """Write core_messages.py: every core message as a literal lupdate can extract."""
    sys.path.insert(0, str(ROOT / "src"))
    from tunehive.core.errors import MESSAGES

    header = CORE_MESSAGES_FILE.read_text(encoding="utf-8").split("CORE_MESSAGES = (")[0]
    lines = [header + "CORE_MESSAGES = ("]
    for value in MESSAGES.values():
        lines.append(f'    QT_TRANSLATE_NOOP("StudioText", {value!r}),')
    lines.append(")")
    CORE_MESSAGES_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    subprocess.run([tool("ruff"), "format", str(CORE_MESSAGES_FILE)], check=True)
    sync_templates()
    return 0


def sync_templates() -> None:
    """Write template_texts.py: every text people read in the task templates."""
    from tunehive.core.templates import all_templates

    texts = list(dict.fromkeys(t for template in all_templates() for t in template.user_texts()))
    header = TEMPLATE_TEXTS_FILE.read_text(encoding="utf-8").split("TEMPLATE_TEXTS = (")[0]
    lines = [header + "TEMPLATE_TEXTS = ("]
    lines += [f'    QT_TRANSLATE_NOOP("TaskTemplate", {value!r}),' for value in texts]
    lines.append(")")
    TEMPLATE_TEXTS_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    subprocess.run([tool("ruff"), "format", str(TEMPLATE_TEXTS_FILE)], check=True)


def check() -> int:
    """Re-extract into a temporary copy and report untranslated strings."""
    failed = False
    for language in LANGUAGES:
        ts_file = TRANSLATIONS / f"tunehive_{language}.ts"
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / ts_file.name
            shutil.copy(ts_file, copy)
            subprocess.run(
                [tool("pyside6-lupdate"), *sources(), *LUPDATE_OPTIONS, "-ts", str(copy)],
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
            [
                tool("pyside6-lupdate"),
                *sources(),
                *LUPDATE_OPTIONS,
                "-no-obsolete",
                "-ts",
                str(ts_file),
            ],
            check=True,
        )
        missing = unfinished(ts_file)
        if missing:
            print(f"{ts_file.name}: {len(missing)} strings still need a translation")
    return 0


if __name__ == "__main__":
    # Source strings contain characters (…, →) a Windows console code page can't print.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--sync-core", action="store_true")
    args = parser.parse_args()
    sys.exit(check() if args.check else sync_core() if args.sync_core else update())
