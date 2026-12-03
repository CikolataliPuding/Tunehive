"""Put Tunehive Panel in one folder for a static host (Cloudflare Pages, Vercel, any server).

    uv run python scripts/build_panel.py [OUT]        # default: dist/panel

The folder holds only the app's own files, plus ``_headers`` (Cloudflare Pages) and
``vercel.json`` (Vercel) with the same locked-down
headers as the Hub, except that the page may call any https Hub (the user enters its
address at sign-in). The page never sees data until the user signs in to their own Hub,
and that Hub must list the site: ``tunehive-hub serve --panel-origin https://SITE``.
"""

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from tunehive.hub.app import LOGO_FILE, PANEL_DIR, PANEL_FILES, PANEL_HEADERS  # noqa: E402

HOSTED_POLICY = PANEL_HEADERS["Content-Security-Policy"].replace(
    "connect-src 'self'", "connect-src https: http://localhost:* http://127.0.0.1:*"
)


def build(out: Path) -> list[str]:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    names = [file for _route, file, _kind in PANEL_FILES]
    for name in names:
        shutil.copyfile(PANEL_DIR / name, out / name)
    shutil.copyfile(LOGO_FILE, out / "logo.svg")
    headers = {**PANEL_HEADERS, "Content-Security-Policy": HOSTED_POLICY}
    config = {
        "cleanUrls": False,
        "headers": [
            {
                "source": "/(.*)",
                "headers": [{"key": key, "value": value} for key, value in headers.items()],
            },
            {
                "source": "/manifest.webmanifest",
                "headers": [{"key": "Content-Type", "value": "application/manifest+json"}],
            },
        ],
    }
    (out / "vercel.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    lines = ["/*", *(f"  {key}: {value}" for key, value in headers.items())]
    lines += ["/manifest.webmanifest", "  Content-Type: application/manifest+json"]
    (out / "_headers").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return [*names, "logo.svg", "vercel.json", "_headers"]


def main(argv: list[str]) -> int:
    out = Path(argv[0]) if argv else ROOT / "dist" / "panel"
    files = build(out)
    print(f"Tunehive Panel in {out} ({len(files)} files).")
    print("Deploy that folder as a static site, then start the Hub with")
    print("  tunehive-hub serve --panel-origin https://<the site's address>")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
