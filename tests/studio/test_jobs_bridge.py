"""Signals from job threads must arrive on the Qt (main) thread."""

import threading
from typing import Any

import pytest
from pytestqt.qtbot import QtBot

from tunehive.protocol.events import UserOffline
from tunehive.studio.jobs import JobBridge


def test_events_and_result_arrive_on_the_ui_thread(qtbot: QtBot) -> None:
    bridge = JobBridge()
    main_thread = threading.get_ident()
    received: list[tuple[str, Any, int]] = []
    bridge.event_received.connect(lambda e: received.append(("event", e, threading.get_ident())))
    bridge.log_received.connect(lambda line: received.append(("log", line, threading.get_ident())))

    event = UserOffline(actor="u_1")

    def fake_wait() -> int:
        # Callbacks fire on the job's threads, like TrainingProcess reader threads do.
        bridge.emit_event(event)
        bridge.emit_log("loading model")
        return 0

    with qtbot.waitSignal(bridge.finished, timeout=5000) as finished:
        bridge.watch(fake_wait)

    assert finished.args == [0]
    qtbot.waitUntil(lambda: len(received) == 2, timeout=5000)
    assert [(kind, value) for kind, value, _ in received] == [
        ("event", event),
        ("log", "loading model"),
    ]
    assert all(thread == main_thread for _, _, thread in received)


def test_errors_in_wait_are_reported(qtbot: QtBot) -> None:
    bridge = JobBridge()

    def broken_wait() -> int:
        raise RuntimeError("job not started")

    with qtbot.waitSignal(bridge.crashed, timeout=5000) as crashed:
        bridge.watch(broken_wait)
    assert crashed.args == ["job not started"]


def test_a_bridge_watches_one_job() -> None:
    bridge = JobBridge()
    bridge.watch(lambda: 0)
    with pytest.raises(RuntimeError):
        bridge.watch(lambda: 0)
