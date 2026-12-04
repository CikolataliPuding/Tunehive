"""Run ssh in its own console window and keep the window open if it fails.

    python -m tunehive.core.ssh.console ssh -o ... -- host 'remote command'

On Windows a console window closes the moment its program ends, so a wrong password
or user name flashed by unread. The command comes in as separate arguments and is
run without a shell, so nothing in it is interpreted twice. Only ssh's own output is
shown; the password is typed into ssh, never read here.
"""

import subprocess
import sys
from contextlib import suppress

KEEP_OPEN = (
    "\nThe connection did not work (ssh exit code {code}). Read the message above.\n"
    "Press Enter to close this window."
)


def main(argv: list[str] | None = None) -> int:
    command = list(sys.argv[1:] if argv is None else argv)
    if not command:
        return 2
    try:
        code = subprocess.run(command, check=False).returncode
    except OSError as exc:
        print(exc)
        code = 255
    if code != 0:
        print(KEEP_OPEN.format(code=code))
        with suppress(EOFError, OSError):  # no keyboard (tests, closed console)
            input()
    return code


if __name__ == "__main__":
    sys.exit(main())
