"""Run blocking work off the UI thread and get the result back on it.

Anything that may take noticeable time (importing torch, reading project files,
estimating memory, opening the event log) goes through :func:`run_in_background`.
"""

from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal

_alive: set["_TaskSignals"] = set()


class _TaskSignals(QObject):
    done = Signal(object)
    failed = Signal(object)
    progress = Signal(int, int)
    update = Signal(object)


class _Task(QRunnable):
    def __init__(self, work: Callable[[], Any], signals: _TaskSignals) -> None:
        super().__init__()
        self._work = work
        self._signals = signals

    def run(self) -> None:
        try:
            result = self._work()
        except Exception as exc:
            self._signals.failed.emit(exc)
            return
        self._signals.done.emit(result)


def run_with_updates(
    work: Callable[[Callable[[Any], None]], Any],
    on_update: Callable[[Any], None],
    on_done: Callable[[Any], None],
    on_error: Callable[[Exception], None] | None = None,
) -> None:
    """Like :func:`run_with_progress`, but ``work`` reports any value (a tuple, say)
    with ``report(value)``; each reaches ``on_update`` on the UI thread."""
    signals = _TaskSignals()
    _alive.add(signals)

    def finish() -> None:
        _alive.discard(signals)

    signals.update.connect(on_update)
    signals.done.connect(on_done)
    signals.done.connect(finish)
    if on_error is not None:
        signals.failed.connect(on_error)
    signals.failed.connect(finish)
    QThreadPool.globalInstance().start(_Task(lambda: work(signals.update.emit), signals))


def run_with_progress(
    work: Callable[[Callable[[int, int], None]], Any],
    on_progress: Callable[[int, int], None],
    on_done: Callable[[Any], None],
    on_error: Callable[[Exception], None] | None = None,
) -> None:
    """Like :func:`run_in_background`; ``work`` gets a ``report(done, total)`` callback
    whose calls reach ``on_progress`` on the UI thread."""
    signals = _TaskSignals()
    _alive.add(signals)

    def finish() -> None:
        _alive.discard(signals)

    signals.progress.connect(on_progress)
    signals.done.connect(on_done)
    signals.done.connect(finish)
    if on_error is not None:
        signals.failed.connect(on_error)
    signals.failed.connect(finish)
    QThreadPool.globalInstance().start(
        _Task(lambda: work(lambda done, total: signals.progress.emit(done, total)), signals)
    )


def run_in_background(
    work: Callable[[], Any],
    on_done: Callable[[Any], None],
    on_error: Callable[[Exception], None] | None = None,
) -> None:
    """Call ``work()`` on a pool thread; ``on_done`` / ``on_error`` run on the UI thread.

    Must be called from the UI thread: the signal object is created here, so Qt
    queues its emissions back to this thread.
    """
    signals = _TaskSignals()
    _alive.add(signals)

    def finish() -> None:
        _alive.discard(signals)

    signals.done.connect(on_done)
    signals.done.connect(finish)
    if on_error is not None:
        signals.failed.connect(on_error)
    signals.failed.connect(finish)
    QThreadPool.globalInstance().start(_Task(work, signals))
