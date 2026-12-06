"""How much one user may ask of the Hub: request rates and stored bytes.

Rates are token buckets kept in memory, one per user (or worker) and route group:
each group refills at ``per_minute`` requests a minute and holds at most ``burst``.
A request that finds its bucket empty is answered ``429`` with ``Retry-After``.
Buckets start full and are forgotten when full again, so memory stays small; a Hub
restart forgets them all, which only ever lets requests through.

Stored bytes (datasets, version packages, training results) count against the user
who uploaded them, or whose job produced them. The quota is checked before an upload
is accepted and again while it streams in.
"""

import math
import threading
import time
from collections.abc import Callable
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

RouteGroup = Literal["events", "uploads", "jobs", "chat"]
"""``events``: posting events (Studio, the CLI, workers). ``uploads``: datasets, version
packages and training results. ``jobs``: submitting and cancelling training jobs.
``chat``: answers (OpenAI-compatible API, Tunehive Chat) and their ratings."""
ROUTE_GROUPS: tuple[RouteGroup, ...] = ("events", "uploads", "jobs", "chat")

GIB = 1024**3
DEFAULT_QUOTA_BYTES = 50 * GIB
MAX_BUCKETS = 10_000
"""Above this many buckets, full ones are dropped (they behave like new ones anyway)."""


class Rate(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    per_minute: Annotated[float, Field(ge=0, le=100_000)]
    """0 turns the limit off for this group."""
    burst: Annotated[int, Field(ge=1, le=100_000)]


class HubLimits(BaseModel):
    """The Hub's limits; ``tunehive-hub serve`` flags change them."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    events: Rate = Rate(per_minute=120, burst=60)
    """Studio sends a batch every 5 s (12 a minute); a worker every 2 s."""
    uploads: Rate = Rate(per_minute=20, burst=10)
    jobs: Rate = Rate(per_minute=30, burst=10)
    chat: Rate = Rate(per_minute=30, burst=10)
    quota_bytes: Annotated[int, Field(ge=0)] = DEFAULT_QUOTA_BYTES
    """Bytes each user may keep on the Hub; 0 means no quota."""

    def rate(self, group: RouteGroup) -> Rate:
        rate: Rate = getattr(self, group)
        return rate


class RateLimiter:
    """Token buckets per (principal, group). Thread-safe: FastAPI runs sync routes in a
    thread pool."""

    def __init__(self, limits: HubLimits, clock: Callable[[], float] = time.monotonic) -> None:
        self.limits = limits
        self._clock = clock
        self._lock = threading.Lock()
        self._buckets: dict[tuple[str, RouteGroup], tuple[float, float]] = {}
        """(tokens, last refill time) per key."""

    def take(self, principal: str, group: RouteGroup) -> int | None:
        """Take one request from the bucket: None if allowed, else seconds to wait."""
        rate = self.limits.rate(group)
        if rate.per_minute == 0:
            return None
        per_second = rate.per_minute / 60
        now = self._clock()
        key = (principal, group)
        with self._lock:
            tokens, since = self._buckets.get(key, (float(rate.burst), now))
            tokens = min(float(rate.burst), tokens + (now - since) * per_second)
            if tokens < 1:
                self._buckets[key] = (tokens, now)
                return max(1, math.ceil((1 - tokens) / per_second))
            self._buckets[key] = (tokens - 1, now)
            if len(self._buckets) > MAX_BUCKETS:
                self._forget_full(now)
        return None

    def _forget_full(self, now: float) -> None:
        full = [key for key, bucket in self._buckets.items() if self._is_full(key, bucket, now)]
        for key in full:
            del self._buckets[key]

    def _is_full(
        self, key: tuple[str, RouteGroup], bucket: tuple[float, float], now: float
    ) -> bool:
        rate = self.limits.rate(key[1])
        tokens, since = bucket
        return tokens + (now - since) * rate.per_minute / 60 >= rate.burst


def parse_size(text: str) -> int:
    """``"50GB"``, ``"500MB"``, ``"2.5GiB"`` or ``"0"`` as bytes (binary units).

    Raises ``ValueError`` for anything else.
    """
    units = {"": 1, "b": 1, "kb": 1024, "kib": 1024, "mb": 1024**2, "mib": 1024**2}
    units |= {"gb": GIB, "gib": GIB, "tb": 1024**4, "tib": 1024**4}
    value = text.strip().lower().replace(" ", "")
    number = value.rstrip("kmgtib")
    unit = value[len(number) :]
    if unit not in units or not number or len(number) > 12:
        raise ValueError(f"not a size: {text!r}")
    try:
        amount = float(number)
    except ValueError:
        amount = math.nan
    if not math.isfinite(amount) or amount < 0:
        raise ValueError(f"not a size: {text!r}")
    return int(amount * units[unit])


def format_size(size: int) -> str:
    """A byte count for people: ``"1.5 GiB"``."""
    amount = float(size)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if amount < 1024:
            return f"{amount:.0f} {unit}" if unit == "B" else f"{amount:.1f} {unit}"
        amount /= 1024
    return f"{amount:.1f} TiB"
