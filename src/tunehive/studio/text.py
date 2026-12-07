"""Translatable, locale-aware text for Studio: events, times, numbers and sizes.

Every user-facing string goes through Qt's translation layer, and numbers through
``QLocale``, so a Turkish UI shows "1,18" where an English one shows "1.18".
"""

from collections.abc import Mapping
from datetime import UTC, datetime

from PySide6.QtCore import QCoreApplication, QLocale

from tunehive.core.errors import MESSAGES, TunehiveError, render_message
from tunehive.protocol.events import (
    AssistantCreated,
    DatasetLoaded,
    DatasetMasked,
    EvaluationDone,
    Event,
    FeedbackReceived,
    KnowledgeIndexed,
    QuestionsGenerated,
    TrainingCancelled,
    TrainingFailed,
    TrainingFinished,
    TrainingStarted,
    UserOffline,
    UserOnline,
    VersionApproved,
    VersionCreated,
    VersionPublished,
    VersionRejected,
    VersionRolledBack,
    VersionSubmitted,
)

# lupdate only extracts translate() calls with a literal context, so every call site
# spells out "StudioText" instead of going through a helper.
translate = QCoreApplication.translate


def short_run(run_id: str) -> str:
    """Run IDs are 12 hex digits; 6 are plenty to tell runs apart on screen."""
    return f"#{run_id[:6]}"


def number(value: float, decimals: int = 2) -> str:
    return QLocale().toString(float(value), "f", decimals)


def integer(value: int) -> str:
    return QLocale().toString(int(value))


def percent(share: float) -> str:
    """A share of 0..1 as a whole percentage in the UI locale ("%42" in Turkish)."""
    locale = QLocale()
    value = locale.toString(round(share * 100))
    if locale.language() == QLocale.Language.Turkish:
        return f"%{value}"
    return f"{value}%"


def file_size(size_bytes: int) -> str:
    """A file size in KB, MB or GB, whichever reads best."""
    if size_bytes >= 1024**3:
        return gigabytes(size_bytes)
    if size_bytes >= 1024**2:
        return translate("StudioText", "%1 MB").replace("%1", number(size_bytes / 1024**2, 1))
    return translate("StudioText", "%1 KB").replace("%1", number(size_bytes / 1024, 1))


def gigabytes(size_bytes: int) -> str:
    return translate("StudioText", "%1 GB").replace("%1", number(size_bytes / 1024**3, 1))


def relative_time(when: datetime, now: datetime | None = None) -> str:
    now = now or datetime.now(UTC)
    seconds = max(0, int((now - when).total_seconds()))
    if seconds < 60:
        return translate("StudioText", "just now")
    if seconds < 3600:
        return translate("StudioText", "%1 min ago").replace("%1", integer(seconds // 60))
    if seconds < 86400:
        return translate("StudioText", "%1 h ago").replace("%1", integer(seconds // 3600))
    return translate("StudioText", "%1 d ago").replace("%1", integer(seconds // 86400))


def run_status(status: str) -> str:
    labels = {
        "running": translate("StudioText", "Running"),
        "finished": translate("StudioText", "Finished"),
        "failed": translate("StudioText", "Failed"),
        "cancelled": translate("StudioText", "Cancelled"),
    }
    return labels.get(status, translate("StudioText", "Unknown"))


def version_state(state: str) -> str:
    """A version's state in the team registry."""
    labels = {
        "local": translate("StudioText", "Not submitted"),
        "submitted": translate("StudioText", "Submitted"),
        "approved": translate("StudioText", "Approved"),
        "rejected": translate("StudioText", "Rejected"),
        "published": translate("StudioText", "Published"),
        "retired": translate("StudioText", "Retired"),
        "rolled_back": translate("StudioText", "Rolled back"),
    }
    return labels.get(state, state)


def role_name(role: str) -> str:
    labels = {
        "admin": translate("StudioText", "admin"),
        "reviewer": translate("StudioText", "reviewer"),
        "builder": translate("StudioText", "builder"),
        "member": translate("StudioText", "member"),
    }
    return labels.get(role, role)


def check_name(check: str) -> str:
    """An eval set check type, as shown to users."""
    names = {
        "exact": translate("StudioText", "Exact"),
        "contains": translate("StudioText", "Contains"),
        "regex": translate("StudioText", "Pattern"),
        "json": translate("StudioText", "JSON"),
        "rouge_l": translate("StudioText", "ROUGE-L"),
        "semantic": translate("StudioText", "Meaning"),
    }
    return names.get(check, check)


def change_name(change: str) -> str:
    """How a question's answer changed compared with the previous version."""
    names = {
        "improved": translate("StudioText", "Improved"),
        "regressed": translate("StudioText", "Regressed"),
        "unchanged": translate("StudioText", "Unchanged"),
    }
    return names.get(change, change)


def error_message(key: str, params: Mapping[str, object] | None = None) -> str:
    """Plain-language error text. Core messages are English until they get translations."""
    if key not in MESSAGES:
        return render_message(key, params)
    template = translate("StudioText", MESSAGES[key])
    try:
        return template.format(**(params or {}))
    except (KeyError, IndexError):
        return template


def exception_message(exc: Exception) -> str:
    """A plain-language message for an error from a background task."""
    if isinstance(exc, TunehiveError):
        return error_message(exc.key, exc.params)
    return str(exc)


def duration(seconds: float) -> str:
    total = max(0, round(seconds))
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return (
            translate("StudioText", "%1 h %2 min")
            .replace("%1", integer(hours))
            .replace("%2", integer(minutes))
        )
    if minutes:
        return translate("StudioText", "%1 min").replace("%1", integer(minutes))
    return translate("StudioText", "%1 s").replace("%1", integer(secs))


def describe_event(event: Event, names: Mapping[str, str]) -> str:
    """One line for the activity feed. ``names`` maps assistant IDs to display names."""
    assistant = names.get(event.assistant_id or "", event.assistant_id or "")
    run = short_run(event.run_id) if event.run_id else ""
    match event:
        case AssistantCreated(payload=p):
            return translate("StudioText", "Created assistant %1").replace("%1", p.name)
        case DatasetLoaded(payload=p):
            return (
                translate("StudioText", "Loaded dataset %1 (%2 rows)")
                .replace("%1", p.dataset_name or translate("StudioText", "unnamed"))
                .replace("%2", integer(p.num_rows))
            )
        case TrainingStarted():
            return (
                translate("StudioText", "Started training %1 for %2")
                .replace("%1", run)
                .replace("%2", assistant)
            )
        case TrainingFinished(payload=p):
            if p.final_loss is None:
                return translate("StudioText", "Finished training %1").replace("%1", run)
            return (
                translate("StudioText", "Finished training %1 · loss %2")
                .replace("%1", run)
                .replace("%2", number(p.final_loss))
            )
        case TrainingFailed():
            return translate("StudioText", "Training %1 failed").replace("%1", run)
        case TrainingCancelled():
            return translate("StudioText", "Cancelled training %1").replace("%1", run)
        case EvaluationDone(payload=p) if "val_loss" in p.metrics:
            return (
                translate("StudioText", "Validated %1 · val loss %2")
                .replace("%1", run)
                .replace("%2", number(p.metrics["val_loss"]))
            )
        case EvaluationDone(payload=p):
            return (
                translate("StudioText", "Evaluated %1: %2 improved, %3 regressed")
                .replace("%1", run)
                .replace("%2", integer(int(p.metrics.get("improved", 0))))
                .replace("%3", integer(int(p.metrics.get("regressed", 0))))
            )
        case VersionCreated():
            return (
                translate("StudioText", "Created version %1 of %2")
                .replace("%1", event.version_id or "")
                .replace("%2", assistant)
            )
        case VersionSubmitted():
            return (
                translate("StudioText", "Submitted version %1 of %2 for review")
                .replace("%1", event.version_id or "")
                .replace("%2", assistant)
            )
        case VersionApproved(payload=p):
            message = (
                translate("StudioText", "Approved their own version %1 of %2")
                if p.self_approved
                else translate("StudioText", "Approved version %1 of %2")
            )
            return message.replace("%1", event.version_id or "").replace("%2", assistant)
        case VersionRejected():
            return (
                translate("StudioText", "Rejected version %1 of %2")
                .replace("%1", event.version_id or "")
                .replace("%2", assistant)
            )
        case VersionPublished():
            return (
                translate("StudioText", "Published version %1 of %2")
                .replace("%1", event.version_id or "")
                .replace("%2", assistant)
            )
        case VersionRolledBack(payload=p):
            return (
                translate("StudioText", "Rolled %2 back from %1 to %3")
                .replace("%1", p.from_version_id)
                .replace("%2", assistant)
                .replace("%3", event.version_id or "")
            )
        case FeedbackReceived(payload=p):
            message = (
                translate("StudioText", "Found an answer of %1 (%2) helpful")
                if p.rating == "up"
                else translate("StudioText", "Found an answer of %1 (%2) not helpful")
            )
            return message.replace("%1", assistant).replace("%2", event.version_id or "")
        case KnowledgeIndexed(payload=p):
            return (
                translate("StudioText", "Indexed %1 documents (%2 passages) for %3")
                .replace("%1", integer(p.documents))
                .replace("%2", integer(p.chunks))
                .replace("%3", assistant)
            )
        case DatasetMasked(payload=p):
            return (
                translate("StudioText", "Masked %1 values in a dataset for %2 (%3 rows left out)")
                .replace("%1", integer(sum(p.masked.values())))
                .replace("%2", assistant)
                .replace("%3", integer(sum(p.removed_rows.values())))
            )
        case QuestionsGenerated(payload=p):
            return (
                translate("StudioText", "Wrote %1 questions for %2 (%3 passed the checks)")
                .replace("%1", integer(p.generated))
                .replace("%2", assistant)
                .replace("%3", integer(p.kept_train + p.kept_eval))
            )
        case UserOnline():
            return translate("StudioText", "Came online")
        case UserOffline():
            return translate("StudioText", "Went offline")
        case _:
            return event.type


def template_text(value: str) -> str:
    """A task template's text (title, guide, ...) in the UI language. The texts are
    listed for the translation tool in ``template_texts.py``."""
    return translate("TaskTemplate", value)


def params_b(value: float) -> str:
    """A model size in billions of parameters: '1.5B'."""
    return translate("StudioText", "%1B").replace("%1", number(value, 1 if value % 1 else 0))
