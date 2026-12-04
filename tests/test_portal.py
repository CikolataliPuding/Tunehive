"""Tunehive's start page (web/portal): its build, its policy, and its address logic."""

import importlib.util
import re
import shutil
import subprocess
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]
PORTAL = ROOT / "web" / "portal"


def build_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "build_portal", ROOT / "scripts" / "build_portal.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_build_holds_the_page_and_a_strict_policy(tmp_path: Path) -> None:
    module = build_module()
    files = module.build(tmp_path / "portal")
    assert sorted(p.name for p in (tmp_path / "portal").iterdir()) == sorted(files)
    headers = (tmp_path / "portal" / "_headers").read_text(encoding="utf-8")
    assert "connect-src 'none'" in headers  # the page talks to no server at all
    assert "frame-ancestors 'none'" in headers


def test_the_page_loads_nothing_from_elsewhere() -> None:
    html = (PORTAL / "index.html").read_text(encoding="utf-8")
    sources = re.findall(r'(?:src|href)="([^"]+)"', html)
    external = [s for s in sources if s.startswith(("http:", "https:", "//"))]
    assert external == ["https://github.com/CikolataliPuding/Tunehive"]  # a plain link
    assert "<script" in html
    assert 'src="portal.js"' in html
    script = (PORTAL / "portal.js").read_text(encoding="utf-8")
    assert "fetch(" not in script
    assert "XMLHttpRequest" not in script


def test_every_text_has_both_languages() -> None:
    html = (PORTAL / "index.html").read_text(encoding="utf-8")
    script = (PORTAL / "portal.js").read_text(encoding="utf-8")
    keys = set(re.findall(r'data-t="([a-z_]+)"', html))
    for key in keys:
        assert re.search(rf"\n  {key}: \[\"[^\n]+\", \"[^\n]+\"\],", script), key


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
def test_address_logic() -> None:
    done = subprocess.run(
        ["node", "--test", str(PORTAL / "address.test.mjs")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr
