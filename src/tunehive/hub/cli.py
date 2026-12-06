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
                       [--certfile FILE --keyfile FILE]     HTTPS
                       [--quota 50GB] [--rate-events N] [--rate-uploads N]
                       [--rate-jobs N] [--rate-chat N]      limits per user
    tunehive-hub usage [--quota 50GB]               stored bytes per user

The database defaults to ``~/.tunehive/hub/hub.sqlite`` (``--db`` or
``$TUNEHIVE_HOME`` change it); uploaded datasets and training results go to a
``files`` folder next to it (``--files``). Tokens are printed, never logged or stored
in clear.
"""

import argparse
import ipaddress
import math
import os
import ssl
import sys
from collections.abc import Sequence
from pathlib import Path

from tunehive.core.identity import tunehive_home
from tunehive.hub.jobs import JobStore
from tunehive.hub.limits import (
    DEFAULT_QUOTA_BYTES,
    ROUTE_GROUPS,
    HubLimits,
    Rate,
    format_size,
    parse_size,
)
from tunehive.hub.store import HubStore
from tunehive.protocol.registry import ROLES

DEFAULT_PORT = 8765
QUOTA_HELP = "storage per user, e.g. 50GB or 500MB; 0 means no quota (default: 50GB)"


def _size(text: str) -> int:
    try:
        return parse_size(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("use a size such as 50GB, 500MB or 0") from exc


def _per_minute(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        value = -1.0
    if not (math.isfinite(value) and 0 <= value <= 100_000):
        raise argparse.ArgumentTypeError("use requests per minute, 0 to 100000 (0: no limit)")
    return value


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
        "--certfile", type=Path, default=None, help="TLS certificate (PEM): serve HTTPS"
    )
    serve.add_argument(
        "--keyfile", type=Path, default=None, help="the certificate's private key (PEM)"
    )
    serve.add_argument("--quota", type=_size, default=DEFAULT_QUOTA_BYTES, help=QUOTA_HELP)
    defaults = HubLimits()
    for group in ROUTE_GROUPS:
        serve.add_argument(
            f"--rate-{group}",
            type=_per_minute,
            default=None,
            metavar="N",
            help=f"{group} requests per user and minute "
            f"(default {defaults.rate(group).per_minute:g}; 0: no limit)",
        )
    serve.add_argument(
        "--panel-origin",
        action="append",
        default=[],
        metavar="URL",
        help="another site allowed to host Tunehive Panel, e.g. https://panel.example.com "
        "(repeatable; the Hub's own /panel/ needs none)",
    )

    usage = commands.add_parser("usage", help="show how much each user stores on the Hub")
    usage.add_argument("--quota", type=_size, default=DEFAULT_QUOTA_BYTES, help=QUOTA_HELP)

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
        return _serve(db, files, args)
    if args.command == "usage":
        return _usage(db, files, args.quota)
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


def _usage(db: Path, files: Path, quota: int) -> int:
    from tunehive.hub.usage import UsageStore

    with HubStore(db) as store:
        rows = UsageStore(store).by_user()
    limit = format_size(quota) if quota else "none"
    print(f"Quota per user: {limit}")
    for row in rows:
        share = f" ({100 * row.stored_bytes / quota:.0f}%)" if quota else ""
        print(
            f"{row.user_id}  {row.display_name:<24} {format_size(row.stored_bytes):>10}{share}"
            f"  {row.files} files"
        )
    counted = sum(row.stored_bytes for row in rows)
    on_disk = _folder_size(files)
    print(f"Files folder: {format_size(on_disk)} on disk ({files})")
    if on_disk > counted:
        print(
            f"Not counted for anyone (stored before quotas, or temporary): "
            f"{format_size(on_disk - counted)}"
        )
    return 0


def _folder_size(folder: Path) -> int:
    if not folder.is_dir():
        return 0
    return sum(path.stat().st_size for path in folder.rglob("*") if path.is_file())


def _limits(args: argparse.Namespace) -> HubLimits:
    """The defaults, with the rates and quota given on the command line."""
    defaults = HubLimits()
    update: dict[str, object] = {"quota_bytes": args.quota}
    for group in ROUTE_GROUPS:
        per_minute = getattr(args, f"rate_{group}")
        if per_minute is not None:
            # A lower rate gets a smaller burst too: never more than a minute's worth.
            burst = max(1, min(defaults.rate(group).burst, math.ceil(per_minute)))
            update[group] = Rate(per_minute=per_minute, burst=burst)
    return HubLimits.model_validate(defaults.model_dump() | update)


def _tls_files(certfile: Path | None, keyfile: Path | None) -> str | None:
    """None if the certificate and key can be used (or neither is given), else why not."""
    if certfile is None and keyfile is None:
        return None
    if certfile is None or keyfile is None:
        return "--certfile and --keyfile go together."
    try:
        context = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
        context.load_cert_chain(certfile, keyfile)
    except OSError:  # ssl.SSLError included
        # Never echo what the files hold: only that they don't fit.
        return "The certificate or key can't be read, or they don't belong together."
    if os.name == "posix" and keyfile.stat().st_mode & 0o077:
        print(f"Warning: others can read {keyfile}; chmod 600 it.", file=sys.stderr)
    return None


def _serve(db: Path, files: Path, args: argparse.Namespace) -> int:
    import uvicorn

    from tunehive.hub.app import check_panel_origin, create_app
    from tunehive.hub.files import FileStore
    from tunehive.hub.serving import ProcessServing

    host: str = args.host
    port: int = args.port
    problem = _tls_files(args.certfile, args.keyfile)
    if problem is not None:
        print(problem, file=sys.stderr)
        return 2
    scheme = "https" if args.certfile else "http"
    if scheme == "http" and not _is_loopback(host):
        print(
            "Warning: the Hub speaks plain HTTP. Outside this computer, use --certfile and "
            "--keyfile, or a reverse proxy with TLS (see the README), so tokens are not "
            "sent in clear.",
            file=sys.stderr,
        )
    try:
        origins = [check_panel_origin(o.rstrip("/").lower()) for o in args.panel_origin]
    except ValueError as exc:
        print(f"--panel-origin: {exc}. Use https://host[:port].", file=sys.stderr)
        return 2
    limits = _limits(args)
    off = [group for group in ROUTE_GROUPS if limits.rate(group).per_minute == 0]
    if off:
        print(f"Note: no rate limit for {', '.join(off)}.", file=sys.stderr)
    if limits.quota_bytes == 0:
        print("Note: no storage quota; users can fill the Hub's disk.", file=sys.stderr)
    from tunehive.core.jobs.awake import stay_awake

    stay_awake("Tunehive Hub is serving the team")
    store = HubStore(db)
    if not store.list_users():
        print("No users yet. Create an admin first: tunehive-hub user add NAME --admin")
    file_store = FileStore(files)
    serving = ProcessServing(file_store, args.models_dir, args.device) if args.answer else None
    base = f"{scheme}://{host}:{port}"
    print(f"Tunehive Hub on {base} (database {db}, files {files})")
    print(f"Tunehive Panel (phone app): {base}/panel/")
    if serving is not None:
        print(f"Answering with published assistants: Tunehive Chat on {base}/chat")
    app = create_app(store, files=file_store, serving=serving, panel_origins=origins, limits=limits)
    try:
        uvicorn.run(
            app,
            host=host,
            port=port,
            log_level="info",
            ssl_certfile=str(args.certfile) if args.certfile else None,
            ssl_keyfile=str(args.keyfile) if args.keyfile else None,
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
