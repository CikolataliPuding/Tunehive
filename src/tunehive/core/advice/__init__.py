"""Rule-based advisors: plain checks that point out likely mistakes before and after a run.

Each advisor is a small pure function with its threshold explained in its docstring. It
returns :class:`Advice` with a message key (English default in
:data:`tunehive.core.errors.MESSAGES`, so UIs can translate it) and, where one change
would help, typed actions a UI can offer as buttons. No model, no network: these are
rules of thumb, and they only advise; nothing is ever blocked by them.

:mod:`.approach` recommends documents only, fine-tuning or both.
"""

from tunehive.core.advice.types import ActionKind, Advice, AdviceAction, Severity

__all__ = ["ActionKind", "Advice", "AdviceAction", "Severity"]
