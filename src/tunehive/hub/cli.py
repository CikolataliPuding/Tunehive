"""``tunehive-hub``: run the Hub and manage its users.

    tunehive-hub user add "Ayşe Yılmaz" [--role admin|reviewer|builder|member]
                                                    prints the new user's token once
    tunehive-hub user role USER_ID ROLE             change what a user may do
    tunehive-hub user list
    tunehive-hub user disable USER_ID
    tunehive-hub user token USER_ID                 a new token; the old one stops working
    tunehive-hub worker add "GPU server 1"          a training server; prints its token once
    tunehive-hub worker list
    tunehive-hub worker disable WORKER_ID
    tunehive-hub worker token WORKER_ID
    tunehive-hub serve [--host 127.0.0.1] [--port 8765] [--panel-origin URL]

The database defaults to ``~/.tunehive/hub/hub.sqlite`` (``--db`` or
``$TUNEHIVE_HOME`` change it); uploaded datasets and training results go to a
``files`` folder next to it (``--files``). Tokens are printed, never logged or stored
in clear.
"""

import argparse
import ipaddress
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from tunehive.core.identity import tunehive_home
from tunehive.hub.jobs import JobStore
from tunehive.hub.store import HubStore
from tunehive.protocol.registry import ROLES

DEFAULT_PORT = 8765


def default_db() -> Path:
    return tunehive_home() / "hub" / "hub.sqlite"


def keep_private(db: Path) -> None:
    """Files the Hub writes are its user's alone: the database holds token hashes and the
    audit log, the files folder datasets and models. On POSIX, new files get mode 0600
    and folders 0700, and an existing database is tightened."""
    if os.name != "posix":
        return  # Windows: files inherit the user profile's ACL
    os.umask(0o077)
    if db.parent.is_dir():
        db.parent.chmod(0o700)
    for path in (db, db.with_name(db.name + "-wal"), db.with_name(db.name + "-shm")):
        if path.is_file():
            path.chmod(0o600)


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(prog="tunehive-hub", description="Tunehive Hub")
    parser.add_argument("--db", type=Path, default=None, help="SQLite database file")
    parser.add_argument(
        "--files", type=Path, default=None, help="folder for datasets and training results"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    serve = commands.add_parser("serve", help="run the Hub")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=DEFAULT_PORT)
    serve.add_argument(
        "--answer",
        action="store_true",
        help="answer with published assistants (OpenAI-compatible API and Tunehive Chat)",
    )
    serve.add_argument(
        "--models-dir", type=Path, default=None, help="base models as <org>/<name> folders"
    )
    serve.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    serve.add_argument(
        "--panel-origin",
        action="append",
        default=[],
        metavar="URL",
        help="another site allowed to host Tunehive Panel, e.g. https://panel.example.com "
        "(repeatable; the Hub's own /panel/ needs none)",
    )

    user = commands.add_parser("user", help="manage users")
    user_commands = user.add_subparsers(dest="user_command", required=True)
    add = user_commands.add_parser("add", help="create a user and print their token")
    add.add_argument("display_name")
    add.add_argument("--admin", action="store_true", help="same as --role admin")
    add.add_argument(
        "--role",
        choices=list(ROLES),
        default=None,
        help="admin: everything; reviewer: approve and publish versions; "
        "builder (default): train and submit; member: use published assistants",
    )
    role = user_commands.add_parser("role", help="change a user's role")
    role.add_argument("user_id")
    role.add_argument("role", choices=list(ROLES))
    user_commands.add_parser("list", help="list users")
    disable = user_commands.add_parser("disable", help="disable a user")
    disable.add_argument("user_id")
    token = user_commands.add_parser("token", help="issue a new token for a user")
    token.add_argument("user_id")

    worker = commands.add_parser("worker", help="manage training servers (workers)")
    worker_commands = worker.add_subparsers(dest="worker_command", required=True)
    worker_add = worker_commands.add_parser("add", help="register a worker, print its token")
    worker_add.add_argument("name")
    worker_commands.add_parser("list", help="list workers")
    worker_disable = worker_commands.add_parser("disable", help="disable a worker")
    worker_disable.add_argument("worker_id")
    worker_token = worker_commands.add_parser("token", help="issue a new token for a worker")
    worker_token.add_argument("worker_id")

    args = parser.parse_args(argv)
    db: Path = args.db or default_db()
    files: Path = args.files or db.parent / "files"
    keep_private(db)
    if args.command == "serve":
        return _serve(
            db,
            files,
            args.host,
            args.port,
            args.answer,
            args.models_dir,
            args.device,
            args.panel_origin,
        )
    if args.command == "worker":
        return _worker_command(db, args)
    with HubStore(db) as store:
        match args.user_command:
            case "add":
                name = args.display_name.strip()
                if not 1 <= len(name) <= 64:
                    print("A display name has 1 to 64 characters.", file=sys.stderr)
                    return 2
                created = store.create_user(name, args.admin, args.role)
                print(f"Created {created.role} {created.user_id} ({created.display_name}).")
                print("Token (shown once, give it to the user privately):")
                print(created.token)
            case "list":
                for u in store.list_users():
                    flags = [u.role] + (["disabled"] if u.disabled else [])
                    seen = u.last_seen.strftime("%Y-%m-%d %H:%M") if u.last_seen else "never"
                    extra = f" [{', '.join(flags)}]" if flags else ""
                    print(f"{u.user_id}  {u.display_name}{extra}  last seen {seen}")
            case "role":
                if not store.set_role(args.user_id, args.role):
                    print(f"No user {args.user_id}.", file=sys.stderr)
                    return 1
                print(f"{args.user_id} is now {args.role}.")
            case "disable":
                if not store.set_disabled(args.user_id, True):
                    print(f"No user {args.user_id}.", file=sys.stderr)
                    return 1
                print(f"Disabled {args.user_id}. Their token no longer works.")
            case "token":
                new = store.reset_token(args.user_id)
                if new is None:
                    print(f"No user {args.user_id}.", file=sys.stderr)
                    return 1
                print("New token (shown once; the old one no longer works):")
                print(new)
    return 0


def _worker_command(db: Path, args: argparse.Namespace) -> int:
    with HubStore(db) as store:
        jobs = JobStore(store)
        match args.worker_command:
            case "add":
                name = args.name.strip()
                if not 1 <= len(name) <= 64:
                    print("A worker name has 1 to 64 characters.", file=sys.stderr)
                    return 2
                created = jobs.create_worker(name)
                print(f"Created worker {created.worker_id} ({created.name}).")
                print("Token (shown once; on the server: tunehive-worker connect URL):")
                print(created.token)
            case "list":
                for w in jobs.list_workers():
                    flag = " [disabled]" if w.disabled else ""
                    seen = w.last_seen.strftime("%Y-%m-%d %H:%M") if w.last_seen else "never"
                    gpu = w.hardware.device_name or w.hardware.device if w.hardware else "-"
                    print(f"{w.worker_id}  {w.name}{flag}  {gpu}  last seen {seen}")
            case "disable":
                if not jobs.set_worker_disabled(args.worker_id, True):
                    print(f"No worker {args.worker_id}.", file=sys.stderr)
                    return 1
                print(f"Disabled {args.worker_id}. Its token no longer works.")
            case "token":
                new = jobs.reset_worker_token(args.worker_id)
                if new is None:
                    print(f"No worker {args.worker_id}.", file=sys.stderr)
                    return 1
                print("New token (shown once; the old one no longer works):")
                print(new)
    return 0


def _serve(
    db: Path,
    files: Path,
    host: str,
    port: int,
    answer: bool,
    models_dir: Path | None,
    device: str,
    panel_origins: list[str],
) -> int:
    import uvicorn

    from tunehive.hub.app import check_panel_origin, create_app
    from tunehive.hub.files import FileStore
    from tunehive.hub.serving import ProcessServing

    if not _is_loopback(host):
        print(
            "Warning: the Hub speaks plain HTTP. Outside this computer, put it behind a "
            "reverse proxy with TLS so tokens are not sent in clear.",
            file=sys.stderr,
        )
    try:
        origins = [check_panel_origin(origin.rstrip("/").lower()) for origin in panel_origins]
    except ValueError as exc:
        print(f"--panel-origin: {exc}. Use https://host[:port].", file=sys.stderr)
        return 2
    from tunehive.core.jobs.awake import stay_awake

    stay_awake("Tunehive Hub is serving the team")
    store = HubStore(db)
    if not store.list_users():
        print("No users yet. Create an admin first: tunehive-hub user add NAME --admin")
    file_store = FileStore(files)
    serving = ProcessServing(file_store, models_dir, device) if answer else None
    print(f"Tunehive Hub on http://{host}:{port} (database {db}, files {files})")
    print(f"Tunehive Panel (phone app): http://{host}:{port}/panel/")
    if serving is not None:
        print(f"Answering with published assistants: Tunehive Chat on http://{host}:{port}/chat")
    try:
        uvicorn.run(
            create_app(store, files=file_store, serving=serving, panel_origins=origins),
            host=host,
            port=port,
            log_level="info",
        )
    finally:
        if serving is not None:
            serving.stop()
        store.close()
    return 0


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


if __name__ == "__main__":
    sys.exit(main())
