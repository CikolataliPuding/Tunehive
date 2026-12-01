"""Turning raw rows into training examples, and identifying dataset versions.

Every example is in prompt/completion form, so the loss is computed on the
response only, not on the instruction or the conversation so far.

* instruction format: ``{"instruction", "input"?, "output"}`` rows. The prompt is
  rendered with the ``instruction-v1`` template; the completion is the output.
* chat format: ``{"messages": [{"role", "content"}, ...]}`` rows. The prompt is
  every message before the last assistant reply; the completion is that reply.
  The base model's own chat template renders them at training time.
"""

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from tunehive.core.errors import TunehiveError

DatasetFormat = Literal["instruction", "chat"]

INSTRUCTION_TEMPLATE_ID = "instruction-v1"
CHAT_TEMPLATE_ID = "chat-v1"

_INSTRUCTION_REQUIRED = ("instruction", "output")
_ROLES = frozenset({"system", "user", "assistant"})

Message = dict[str, str]


class PreparedDataset(BaseModel):
    """Training examples plus the identity of this dataset version."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    format: DatasetFormat
    version_id: str
    template_id: str
    examples: list[dict[str, Any]]
    """``{"prompt": ..., "completion": ...}`` items, ready for the trainer."""

    @property
    def num_rows(self) -> int:
        return len(self.examples)


def prepare_dataset(
    rows: Sequence[Mapping[str, Any]],
    name: str,
    dataset_format: DatasetFormat | Literal["auto"] = "auto",
) -> PreparedDataset:
    """Validate and format rows. Raises :class:`TunehiveError` with a plain message."""
    if dataset_format == "auto":
        dataset_format = detect_format(rows)
    if dataset_format == "chat":
        validate_chat_rows(rows)
        examples = [chat_example(row["messages"]) for row in rows]
        template_id = CHAT_TEMPLATE_ID
    else:
        validate_instruction_rows(rows)
        examples = [instruction_example(row) for row in rows]
        template_id = INSTRUCTION_TEMPLATE_ID
    return PreparedDataset(
        name=name,
        format=dataset_format,
        version_id=dataset_version_id(examples, template_id),
        template_id=template_id,
        examples=examples,
    )


def detect_format(rows: Sequence[Mapping[str, Any]]) -> DatasetFormat:
    with_messages = sum(1 for row in rows if "messages" in row)
    if with_messages == 0:
        return "instruction"
    if with_messages < len(rows):
        raise TunehiveError(
            "dataset.missing_column", column="messages", count=len(rows) - with_messages
        )
    return "chat"


# --- instruction format ---------------------------------------------------------------


def instruction_prompt(row: Mapping[str, Any]) -> str:
    parts = [f"### Instruction:\n{row['instruction'].strip()}"]
    extra_input = row.get("input")
    if isinstance(extra_input, str) and extra_input.strip():
        parts.append(f"### Input:\n{extra_input.strip()}")
    parts.append("### Response:\n")
    return "\n\n".join(parts)


def instruction_example(row: Mapping[str, Any]) -> dict[str, Any]:
    return {"prompt": instruction_prompt(row), "completion": row["output"].strip()}


def validate_instruction_rows(rows: Sequence[Mapping[str, Any]]) -> None:
    """Raise a plain-language error naming the first problem column and how many rows."""
    for column in _INSTRUCTION_REQUIRED:
        missing = sum(1 for row in rows if not _non_empty_text(row.get(column)))
        if missing:
            raise TunehiveError("dataset.missing_column", column=column, count=missing)
    wrong = sum(1 for row in rows if "input" in row and not isinstance(row["input"], str | None))
    if wrong:
        raise TunehiveError("dataset.wrong_type", column="input", count=wrong)


# --- chat format ----------------------------------------------------------------------


def chat_example(messages: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    cleaned = [_clean_message(m) for m in messages]
    last_reply = _last_assistant_index(cleaned)
    return {"prompt": cleaned[:last_reply], "completion": [cleaned[last_reply]]}


def validate_chat_rows(rows: Sequence[Mapping[str, Any]]) -> None:
    malformed = sum(1 for row in rows if not _is_valid_conversation(row.get("messages")))
    if malformed:
        raise TunehiveError("dataset.messages_invalid", count=malformed)
    no_reply = 0
    for row in rows:
        messages = [_clean_message(m) for m in row["messages"]]
        last_reply = _last_assistant_index(messages)
        if last_reply < 1 or not any(m["role"] == "user" for m in messages[:last_reply]):
            no_reply += 1
    if no_reply:
        raise TunehiveError("dataset.no_assistant_reply", count=no_reply)


def _is_valid_conversation(messages: object) -> bool:
    if not isinstance(messages, list) or not messages:
        return False
    for message in messages:
        if not isinstance(message, dict) or message.get("role") not in _ROLES:
            return False
        content = message.get("content")
        if not isinstance(content, str):
            return False
        if message["role"] != "system" and not content.strip():
            return False
    return True


def _clean_message(message: Mapping[str, Any]) -> Message:
    """Keep only role and content; other keys (tool calls, names) are not supported yet."""
    return {"role": str(message["role"]), "content": str(message["content"])}


def _last_assistant_index(messages: Sequence[Message]) -> int:
    for index in range(len(messages) - 1, -1, -1):
        if messages[index]["role"] == "assistant":
            return index
    return -1


# --- identity -------------------------------------------------------------------------


def dataset_version_id(examples: Sequence[Mapping[str, Any]], template_id: str) -> str:
    """Content hash of the formatted examples and template: same input, same version."""
    digest = hashlib.sha256()
    parts = [template_id] + [
        json.dumps(example, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        for example in examples
    ]
    for part in parts:
        encoded = part.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return f"sha256:{digest.hexdigest()}"


def _non_empty_text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())
