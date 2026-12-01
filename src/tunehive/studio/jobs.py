"""Bridges job subprocesses (training, evaluation) to the Qt UI thread.

Job callbacks run on reader threads and ``wait()`` blocks, so neither may touch
widgets. :class:`JobBridge` re-emits them as Qt signals; because the bridge lives on
the UI thread, Qt delivers the signals there (queued connections).

Usage::

    bridge = JobBridge()
    bridge.event_received.connect(progress_view.add_event)
    bridge.finished.connect(on_done)
    process = TrainingProcess(config, bridge.emit_event, bridge.emit_log)
    process.start()
    bridge.watch(process.wait)
"""

import threading
from collections.abc import Callable

from PySide6.QtCore import QObject, Signal

from tunehive.protocol.events import Event


class JobBridge(QObject):
    event_received = Signal(object)
    """An :class:`~tunehive.protocol.events.Event` from the job."""
    log_received = Signal(str)
    finished = Signal(object)
    """Whatever ``wait()`` returned (an exit code or a ``JobResult``)."""
    crashed = Signal(str)
    """``wait()`` itself raised; the argument is the error text."""

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._watcher: threading.Thread | None = None

    def emit_event(self, event: Event) -> None:
        """Pass as the job's ``on_event`` callback. Safe from any thread."""
        self.event_received.emit(event)

    def emit_log(self, line: str) -> None:
        """Pass as the job's ``on_log`` callback. Safe from any thread."""
        self.log_received.emit(line)

    def watch(self, wait: Callable[[], object]) -> None:
        """Call ``wait`` on a background thread and emit ``finished`` with its result."""
        if self._watcher is not None:
            raise RuntimeError("this bridge is already watching a job")

        def run() -> None:
            try:
                result = wait()
            except Exception as exc:
                self.crashed.emit(str(exc))
                return
            self.finished.emit(result)

        self._watcher = threading.Thread(target=run, name="tunehive-job-watcher", daemon=True)
        self._watcher.start()
