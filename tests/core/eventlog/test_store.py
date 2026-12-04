from pathlib import Path

from tunehive.core.eventlog.store import EventLog
from tunehive.protocol.events import (
    TrainingCancelled,
    TrainingCancelledPayload,
    TrainingProgress,
    TrainingProgressPayload,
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


def progress(run_id: str, step: int) -> TrainingProgress:
    return TrainingProgress(
        actor="u_1",
        assistant_id="asst",
        run_id=run_id,
        payload=TrainingProgressPayload(step=step, total_steps=100, loss=1.0),
    )


def test_latest_reads_only_the_newest_events(tmp_path: Path) -> None:
    with EventLog(tmp_path / "events.sqlite") as log:
        first = cancelled("r1", 1)
        log.append(first)
        log.append_many([progress("r2", s) for s in range(50)])
        last = cancelled("r2", 50)
        log.append(last)
        assert log.latest(5, frozenset({"training.progress"})) == [last, first]
        assert [e.type for e in log.latest(2)] == ["training.cancelled", "training.progress"]


def test_a_run_outline_skips_all_but_the_newest_progress(tmp_path: Path) -> None:
    with EventLog(tmp_path / "events.sqlite") as log:
        steps = [progress("r1", s) for s in range(20)]
        end = cancelled("r1", 19)
        log.append_many([*steps, end])
        log.append(progress("r2", 1))
        assert log.run_outline("r1") == [steps[-1], end]
        assert log.run_outline("missing") == []


def test_events_from_the_hub_are_stored_as_synced(tmp_path: Path) -> None:
    with EventLog(tmp_path / "events.sqlite") as log:
        pulled, mine = progress("r1", 1), progress("r1", 2)
        assert log.append_many([pulled], synced=True) == [True]
        assert log.append_many([pulled, mine]) == [False, True]
        assert [event for _seq, event in log.unsynced()] == [mine]  # never sent back
