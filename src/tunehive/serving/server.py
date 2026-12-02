"""The serving process: one version, answering the Hub on 127.0.0.1 only.

    python -m tunehive.serving.server --version-dir DIR --port PORT [--models-dir DIR]

The shared secret comes from ``$TUNEHIVE_SERVING_SECRET`` (not the command line,
which other local users can see); every request must carry it. The model is loaded
before the server starts listening, so a successful ``/health`` means it is ready.
"""

import argparse
import os
import secrets
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Protocol

from tunehive.protocol.serving import SERVING_SECRET_HEADER, GenerateRequest, GenerateResult

if TYPE_CHECKING:
    from fastapi import FastAPI

SECRET_ENV = "TUNEHIVE_SERVING_SECRET"


class Generator(Protocol):
    def generate(self, request: GenerateRequest) -> GenerateResult: ...


def create_app(model: Generator, secret: str) -> "FastAPI":
    from fastapi import FastAPI, Header, HTTPException

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    def check(given: str | None) -> None:
        if given is None or not secrets.compare_digest(given, secret):
            raise HTTPException(status_code=401)

    @app.get("/health")
    def health(
        token: Annotated[str | None, Header(alias=SERVING_SECRET_HEADER)] = None,
    ) -> dict[str, str]:
        check(token)
        return {"status": "ok"}

    @app.post("/generate")
    def generate(
        request: GenerateRequest,
        token: Annotated[str | None, Header(alias=SERVING_SECRET_HEADER)] = None,
    ) -> GenerateResult:
        check(token)
        return model.generate(request)

    return app


def process_alive(pid: int) -> bool:
    """Whether a process exists, without signalling it (also on Windows)."""
    if sys.platform == "win32":
        import ctypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        synchronize, still_active = 0x00100000 | 0x1000, 259
        handle = kernel32.OpenProcess(synchronize, False, pid)
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
            return code.value == still_active
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)  # POSIX: signal 0 only checks
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def watch_parent(pid: int, interval: float = 5.0) -> None:
    """Exit this process when the Hub that started it is gone, so a model never
    stays loaded (holding GPU memory) after the Hub was killed."""
    import threading
    import time

    def watch() -> None:
        while process_alive(pid):
            time.sleep(interval)
        os._exit(0)

    threading.Thread(target=watch, daemon=True).start()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tunehive-serving")
    parser.add_argument("--version-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--models-dir", type=Path, default=None)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument(
        "--parent-pid", type=int, default=None, help="exit when this process (the Hub) is gone"
    )
    args = parser.parse_args(argv)
    secret = os.environ.get(SECRET_ENV, "")
    if len(secret) < 16:
        print("The serving secret is missing.", file=sys.stderr)
        return 2

    import uvicorn

    from tunehive.core.jobs.awake import stay_awake
    from tunehive.serving.model import ServedModel

    stay_awake("Tunehive is serving an assistant")
    if args.parent_pid is not None:
        watch_parent(args.parent_pid)
    model = ServedModel(args.version_dir, args.models_dir, args.device)
    app = create_app(model, secret)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
