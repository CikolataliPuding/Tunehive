from pathlib import Path
from typing import Any

import pytest

from tunehive.core.datasets.formatting import (
    CHAT_TEMPLATE_ID,
    INSTRUCTION_TEMPLATE_ID,
    dataset_version_id,
    instruction_example,
    prepare_dataset,
)
from tunehive.core.datasets.loading import dataset_name_from_path, read_jsonl
from tunehive.core.errors import TunehiveError


def test_reads_fixture_with_turkish_text(instructions_jsonl: Path) -> None:
    rows = read_jsonl(instructions_jsonl)
    assert len(rows) == 12
    assert any("Yağ seviyesini" in row["output"] for row in rows)


def test_missing_file_gives_plain_error(tmp_path: Path) -> None:
    with pytest.raises(TunehiveError) as info:
        read_jsonl(tmp_path / "nope.jsonl")
    assert info.value.key == "dataset.file_not_found"


def test_invalid_json_names_the_line(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text('{"instruction": "a", "output": "b"}\n{not json\n', encoding="utf-8")
    with pytest.raises(TunehiveError) as info:
        read_jsonl(path)
    assert info.value.message == "Line 2 of the dataset is not valid JSON."


def test_empty_file_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "empty.jsonl"
    path.write_text("\n\n", encoding="utf-8")
    with pytest.raises(TunehiveError, match="no rows"):
        read_jsonl(path)


# --- instruction format ---------------------------------------------------------------


def test_missing_column_reports_row_count() -> None:
    rows = [{"instruction": "a", "output": "b"}, {"instruction": "c"}, {"instruction": "d"}]
    with pytest.raises(TunehiveError) as info:
        prepare_dataset(rows, name="x")
    assert info.value.message == "The 'output' column is missing or empty in 2 rows."


def test_instruction_example_splits_prompt_and_completion() -> None:
    example = instruction_example({"instruction": "Translate", "input": "Hi", "output": "Merhaba "})
    assert example == {
        "prompt": "### Instruction:\nTranslate\n\n### Input:\nHi\n\n### Response:\n",
        "completion": "Merhaba",
    }
    no_input = instruction_example({"instruction": "a", "output": "b"})
    assert "### Input" not in no_input["prompt"]


def test_instruction_dataset_is_detected(instructions_jsonl: Path) -> None:
    dataset = prepare_dataset(read_jsonl(instructions_jsonl), name="instructions")
    assert dataset.format == "instruction"
    assert dataset.template_id == INSTRUCTION_TEMPLATE_ID
    assert dataset.num_rows == 12


# --- chat format ----------------------------------------------------------------------


def test_chat_dataset_is_detected_and_split_on_last_reply(chat_jsonl: Path) -> None:
    dataset = prepare_dataset(read_jsonl(chat_jsonl), name="chat")
    assert dataset.format == "chat"
    assert dataset.template_id == CHAT_TEMPLATE_ID
    multi_turn = dataset.examples[3]
    assert [m["role"] for m in multi_turn["prompt"]] == ["user", "assistant", "user"]
    assert multi_turn["completion"] == [
        {"role": "assistant", "content": "The minimum operating pressure is 6 bar."}
    ]


def test_extra_message_keys_are_dropped() -> None:
    rows = [
        {
            "messages": [
                {"role": "user", "content": "hi", "name": "ayse"},
                {"role": "assistant", "content": "hello", "tool_calls": None},
            ]
        }
    ]
    example = prepare_dataset(rows, name="x").examples[0]
    assert example == {
        "prompt": [{"role": "user", "content": "hi"}],
        "completion": [{"role": "assistant", "content": "hello"}],
    }


def msgs(*pairs: tuple[str, Any]) -> dict[str, Any]:
    return {"messages": [{"role": role, "content": content} for role, content in pairs]}


@pytest.mark.parametrize(
    ("bad_row", "key"),
    [
        ({"messages": "not a list"}, "dataset.messages_invalid"),
        ({"messages": []}, "dataset.messages_invalid"),
        (msgs(("user", "hi"), ("bot", "hello")), "dataset.messages_invalid"),
        (msgs(("user", "hi"), ("assistant", 42)), "dataset.messages_invalid"),
        (msgs(("user", "hi"), ("assistant", "  ")), "dataset.messages_invalid"),
        (msgs(("user", "only a question")), "dataset.no_assistant_reply"),
        (msgs(("assistant", "hello"), ("user", "hi")), "dataset.no_assistant_reply"),
        (msgs(("system", "rules"), ("assistant", "hello")), "dataset.no_assistant_reply"),
    ],
)
def test_invalid_conversations_are_counted(bad_row: dict[str, Any], key: str) -> None:
    good = msgs(("user", "hi"), ("assistant", "hello"))
    with pytest.raises(TunehiveError) as info:
        prepare_dataset([good, bad_row, bad_row], name="x")
    assert info.value.key == key
    assert info.value.params["count"] == 2


def test_mixed_formats_are_rejected() -> None:
    rows = [msgs(("user", "hi"), ("assistant", "hello")), {"instruction": "a", "output": "b"}]
    with pytest.raises(TunehiveError) as info:
        prepare_dataset(rows, name="x")
    assert info.value.message == "The 'messages' column is missing or empty in 1 rows."


def test_format_can_be_forced() -> None:
    rows = [msgs(("user", "hi"), ("assistant", "hello"))]
    with pytest.raises(TunehiveError) as info:
        prepare_dataset(rows, name="x", dataset_format="instruction")
    assert info.value.key == "dataset.missing_column"


# --- identity -------------------------------------------------------------------------


def test_version_id_is_stable_and_content_sensitive() -> None:
    examples = [{"prompt": "one", "completion": "two"}]
    a = dataset_version_id(examples, INSTRUCTION_TEMPLATE_ID)
    assert a == dataset_version_id([{"completion": "two", "prompt": "one"}], "instruction-v1")
    assert a.startswith("sha256:")
    assert a != dataset_version_id([{"prompt": "one", "completion": "two!"}], "instruction-v1")
    assert a != dataset_version_id(examples, "other-template")
    assert a != dataset_version_id([{"prompt": "onetwo", "completion": ""}], "instruction-v1")


def test_dataset_name_never_contains_the_path() -> None:
    path = Path("C:/Users/someone/data/bakım kayıtları.jsonl")
    assert dataset_name_from_path(path) == "bakım kayıtları"
    assert dataset_name_from_path(Path(".hidden.jsonl")) == "hidden"
