from pathlib import Path

from tunehive.core.eventlog.store import EventLog
from tunehive.protocol.events import (
    TrainingCancelled,
    TrainingCancelledPayload,
    UserOffline,
)


def cancelled(run_id: str, step: int) -> TrainingCancelled:
    return TrainingCancelled(
        actor="u_1",
        assistant_id="asst",
        run_id=run_id,
        payload=TrainingCancelledPayload(step=step),
    )


def test_append_is_idempotent_and_ordered(tmp_path: Path) -> None:
    first, second = cancelled("r1", 1), cancelled("r2", 2)
    with EventLog(tmp_path / "events.sqlite") as log:
        assert log.append(first)
        assert not log.append(first)
        assert log.append(second)
        assert log.events() == [first, second]
        assert log.events(run_id="r2") == [second]


def test_events_survive_reopening(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "events.sqlite"
    event = UserOffline(actor="u_1")
    with EventLog(path) as log:
        log.append(event)
    with EventLog(path) as log:
        assert log.events() == [event]


def test_unsynced_events_can_be_marked_synced(tmp_path: Path) -> None:
    with EventLog(tmp_path / "events.sqlite") as log:
        for step in range(3):
            log.append(cancelled("r1", step))
        pending = log.unsynced()
        assert [e.payload.step for _, e in pending] == [0, 1, 2]  # type: ignore[union-attr]
        log.mark_synced([seq for seq, _ in pending[:2]])
        assert [seq for seq, _ in log.unsynced()] == [pending[2][0]]
