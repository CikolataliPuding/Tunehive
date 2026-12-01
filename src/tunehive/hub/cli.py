"""``tunehive-hub``: run the Hub and manage its users.

    tunehive-hub user add "Ayşe Yılmaz" [--admin]   prints the new user's token once
    tunehive-hub user list
    tunehive-hub user disable USER_ID
    tunehive-hub user token USER_ID                 a new token; the old one stops working
    tunehive-hub serve [--host 127.0.0.1] [--port 8765]

The database defaults to ``~/.tunehive/hub/hub.sqlite`` (``--db`` or
``$TUNEHIVE_HOME`` change it). Tokens are printed, never logged or stored in clear.
"""

import argparse
import ipaddress
import sys
from collections.abc import Sequence
from pathlib import Path

from tunehive.core.identity import tunehive_home
from tunehive.hub.store import HubStore

DEFAULT_PORT = 8765


def default_db() -> Path:
    return tunehive_home() / "hub" / "hub.sqlite"


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(prog="tunehive-hub", description="Tunehive Hub")
    parser.add_argument("--db", type=Path, default=None, help="SQLite database file")
    commands = parser.add_subparsers(dest="command", required=True)

    serve = commands.add_parser("serve", help="run the Hub")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=DEFAULT_PORT)

    user = commands.add_parser("user", help="manage users")
    user_commands = user.add_subparsers(dest="user_command", required=True)
    add = user_commands.add_parser("add", help="create a user and print their token")
    add.add_argument("display_name")
    add.add_argument("--admin", action="store_true")
    user_commands.add_parser("list", help="list users")
    disable = user_commands.add_parser("disable", help="disable a user")
    disable.add_argument("user_id")
    token = user_commands.add_parser("token", help="issue a new token for a user")
    token.add_argument("user_id")

    args = parser.parse_args(argv)
    db: Path = args.db or default_db()
    if args.command == "serve":
        return _serve(db, args.host, args.port)
    with HubStore(db) as store:
        match args.user_command:
            case "add":
                name = args.display_name.strip()
                if not 1 <= len(name) <= 64:
                    print("A display name has 1 to 64 characters.", file=sys.stderr)
                    return 2
                created = store.create_user(name, args.admin)
                role = "admin" if created.is_admin else "user"
                print(f"Created {role} {created.user_id} ({created.display_name}).")
                print("Token (shown once, give it to the user privately):")
                print(created.token)
            case "list":
                for u in store.list_users():
                    flags = [f for f, on in (("admin", u.is_admin), ("disabled", u.disabled)) if on]
                    seen = u.last_seen.strftime("%Y-%m-%d %H:%M") if u.last_seen else "never"
                    extra = f" [{', '.join(flags)}]" if flags else ""
                    print(f"{u.user_id}  {u.display_name}{extra}  last seen {seen}")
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


def _serve(db: Path, host: str, port: int) -> int:
    import uvicorn

    from tunehive.hub.app import create_app

    if not _is_loopback(host):
        print(
            "Warning: the Hub speaks plain HTTP. Outside this computer, put it behind a "
            "reverse proxy with TLS so tokens are not sent in clear.",
            file=sys.stderr,
        )
    store = HubStore(db)
    if not store.list_users():
        print("No users yet. Create an admin first: tunehive-hub user add NAME --admin")
    print(f"Tunehive Hub on http://{host}:{port} (database {db})")
    try:
        uvicorn.run(create_app(store), host=host, port=port, log_level="info")
    finally:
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
