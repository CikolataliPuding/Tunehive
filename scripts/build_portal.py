"""Put Tunehive's start page in one folder for a static host (Cloudflare Pages).

    uv run python scripts/build_portal.py        # writes dist/portal (replaced each time)

The page remembers Hub addresses in the browser and opens a Hub's own panel. It loads
nothing from elsewhere and sends nothing anywhere, so its policy allows no connections
at all. ``_headers`` holds the policy for Cloudflare Pages.
"""

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "web" / "portal"
LOGO_NAME = "logo.svg"
LOGO = ROOT / "src" / "tunehive" / "assets" / LOGO_NAME
OUT = ROOT / "dist" / "portal"
"""Always here: the script never deletes a folder it was pointed at."""

FILES = ("index.html", "portal.js", "address.js", "portal.css")
HEADERS = {
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; "
        "connect-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "X-Frame-Options": "DENY",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
    "Cross-Origin-Opener-Policy": "same-origin",
}


def build(out: Path = OUT) -> list[str]:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for name in FILES:
        shutil.copyfile(SOURCE / name, out / name)
    shutil.copyfile(LOGO, out / LOGO_NAME)
    lines = ["/*", *(f"  {key}: {value}" for key, value in HEADERS.items())]
    (out / "_headers").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return [*FILES, LOGO_NAME, "_headers"]


def main() -> int:
    files = build()
    print(f"Tunehive start page in {OUT} ({len(files)} files).")
    print("Upload that folder to Cloudflare Pages, then add your domain under Custom domains.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
