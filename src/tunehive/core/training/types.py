"""Light types and names shared by training, evaluation and the project code.

Kept apart from ``callback.py`` so that importing them does not import transformers
(and torch): the CLI and Studio start much faster without it.
"""

from collections.abc import Callable
from typing import TypedDict

from tunehive.protocol.events import Event

EventSink = Callable[[Event], None]

ADAPTER_DIR = "adapter"
"""Where a run saves its LoRA adapter, inside the run folder."""


class RunIds(TypedDict):
    actor: str
    assistant_id: str
    run_id: str
