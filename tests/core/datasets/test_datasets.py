from pathlib import Path

import pytest

from tunehive.core.datasets.formatting import (
    INSTRUCTION_TEMPLATE_ID,
    dataset_version_id,
    format_instruction_row,
    prepare_instruction_dataset,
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


def test_missing_column_reports_row_count() -> None:
    rows = [{"instruction": "a", "output": "b"}, {"instruction": "c"}, {"instruction": "d"}]
    with pytest.raises(TunehiveError) as info:
        prepare_instruction_dataset(rows, name="x")
    assert info.value.message == "The 'output' column is missing or empty in 2 rows."


def test_formatting_includes_optional_input() -> None:
    text = format_instruction_row({"instruction": "Translate", "input": "Hi", "output": "Merhaba"})
    assert text == "### Instruction:\nTranslate\n\n### Input:\nHi\n\n### Response:\nMerhaba"
    assert "### Input" not in format_instruction_row({"instruction": "a", "output": "b"})


def test_version_id_is_stable_and_content_sensitive() -> None:
    a = dataset_version_id(["one", "two"], INSTRUCTION_TEMPLATE_ID)
    assert a == dataset_version_id(["one", "two"], INSTRUCTION_TEMPLATE_ID)
    assert a.startswith("sha256:")
    assert a != dataset_version_id(["one", "two!"], INSTRUCTION_TEMPLATE_ID)
    assert a != dataset_version_id(["one", "two"], "other-template")
    assert a != dataset_version_id(["onetwo"], INSTRUCTION_TEMPLATE_ID)


def test_dataset_name_never_contains_the_path() -> None:
    path = Path("C:/Users/someone/data/bakım kayıtları.jsonl")
    assert dataset_name_from_path(path) == "bakım kayıtları"
    assert dataset_name_from_path(Path(".hidden.jsonl")) == "hidden"
