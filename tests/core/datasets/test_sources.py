"""CSV and Parquet files, column mapping, and fetching datasets from the Hub."""

import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from tunehive.core.datasets.formatting import prepare_dataset
from tunehive.core.datasets.loading import load_rows, read_rows
from tunehive.core.datasets.preview import preview_dataset
from tunehive.core.datasets.sources import DatasetRef, fetch_dataset, read_provenance
from tunehive.core.errors import TunehiveError

ROWS = [
    {"instruction": "Basınç kaç bar olmalı?", "input": "", "output": "En fazla 10 bar, değil mi?"},
    {
        "instruction": "Yağ filtresi, ne zaman?",
        "input": "Model X",
        "output": "2000 saatte bir.\nKontrol et.",
    },
]


def write_csv(path: Path, header: list[str], rows: list[list[str]]) -> Path:
    import csv

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def test_csv_with_turkish_text_commas_and_newlines(tmp_path: Path) -> None:
    path = write_csv(
        tmp_path / "bakim.csv",
        ["instruction", "input", "output"],
        [[r["instruction"], r["input"], r["output"]] for r in ROWS],
    )
    assert read_rows(path) == ROWS


def test_same_data_gives_the_same_dataset_version_in_any_format(tmp_path: Path) -> None:
    jsonl = tmp_path / "a.jsonl"
    jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in ROWS), encoding="utf-8")
    csv_path = write_csv(
        tmp_path / "a.csv",
        ["instruction", "input", "output"],
        [[r["instruction"], r["input"], r["output"]] for r in ROWS],
    )
    parquet = tmp_path / "a.parquet"
    pq.write_table(pa.Table.from_pylist(ROWS), parquet)
    ids = {prepare_dataset(read_rows(p), name="a").version_id for p in (jsonl, csv_path, parquet)}
    assert len(ids) == 1


def test_chat_data_in_csv_and_parquet(tmp_path: Path) -> None:
    conversation = [
        {"role": "user", "content": "Kayış nasıl kontrol edilir?"},
        {"role": "assistant", "content": "Gerginliğe bak."},
    ]
    csv_path = write_csv(tmp_path / "chat.csv", ["messages"], [[json.dumps(conversation)]])
    assert read_rows(csv_path) == [{"messages": conversation}]

    parquet = tmp_path / "chat.parquet"
    pq.write_table(pa.Table.from_pylist([{"messages": conversation}]), parquet)
    assert read_rows(parquet) == [{"messages": conversation}]
    assert prepare_dataset(read_rows(parquet), name="chat").format == "chat"


@pytest.mark.parametrize(
    ("name", "content", "key"),
    [
        ("bad.csv", "instruction,output\na,b,c\n", "dataset.invalid_csv"),
        ("empty.csv", "instruction,output\n", "dataset.empty"),
        ("bad.parquet", "not parquet", "dataset.unreadable_parquet"),
        ("data.xlsx", "x", "dataset.unsupported_format"),
    ],
)
def test_unreadable_files_give_plain_errors(
    tmp_path: Path, name: str, content: str, key: str
) -> None:
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")
    with pytest.raises(TunehiveError) as info:
        read_rows(path)
    assert info.value.key == key
    assert "line" not in info.value.params or info.value.params["line"] == 2


def test_common_column_names_are_mapped_and_reported(tmp_path: Path) -> None:
    path = write_csv(
        tmp_path / "qa.csv", ["question", "answer", "source"], [["Basınç?", "10 bar", "manual"]]
    )
    loaded = load_rows(path)
    assert loaded.rows == [{"source": "manual", "instruction": "Basınç?", "output": "10 bar"}]
    assert loaded.mapped_columns == {"instruction": "question", "output": "answer"}

    preview = preview_dataset(path)
    assert preview.warnings[0].key == "dataset.columns_mapped"
    assert preview.warnings[0].params == {"mapping": "question → instruction, answer → output"}


def test_sharegpt_conversations_become_messages(tmp_path: Path) -> None:
    rows = [
        {
            "conversations": [
                {"from": "system", "value": "Kısa cevap ver."},
                {"from": "human", "value": "Basınç?"},
                {"from": "gpt", "value": "10 bar."},
            ]
        }
    ]
    path = tmp_path / "share.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)
    loaded = load_rows(path)
    assert [m["role"] for m in loaded.rows[0]["messages"]] == ["system", "user", "assistant"]
    assert loaded.mapped_columns == {"messages": "conversations"}


def test_documented_columns_are_never_renamed() -> None:
    from tunehive.core.datasets.loading import map_columns

    rows: list[dict[str, Any]] = [{"instruction": "a", "output": "b", "answer": "c"}]
    assert map_columns(rows) == (rows, {})
    unknown: list[dict[str, Any]] = [{"text": "a"}]
    assert map_columns(unknown) == (unknown, {})


# --- fetching ----------------------------------------------------------------------------


def test_local_reference_is_the_file_itself(tmp_path: Path) -> None:
    path = tmp_path / "a.csv"
    path.write_text("instruction,output\na,b\n", encoding="utf-8")
    assert fetch_dataset(DatasetRef(ref=str(path)), tmp_path / "data") == path
    with pytest.raises(TunehiveError) as info:
        fetch_dataset(DatasetRef(ref=str(tmp_path / "missing.csv")), tmp_path / "data")
    assert info.value.key == "dataset.file_not_found"


def test_hub_dataset_is_saved_locally_with_its_provenance(tmp_path: Path) -> None:
    from datasets import Dataset

    asked: list[DatasetRef] = []

    def loader(ref: DatasetRef) -> Any:
        asked.append(ref)
        return Dataset.from_list([{"question": "Basınç?", "answer": "10 bar"}] * 3)

    def info(repo_id: str, revision: str | None) -> tuple[str | None, str | None]:
        return "abc123def456", "apache-2.0"

    ref = DatasetRef(source="hf", ref="org/bakim-qa", split="train")
    path = fetch_dataset(ref, tmp_path / "data", loader=loader, info=info)
    assert path == tmp_path / "data" / "org--bakim-qa--train.parquet"
    assert asked[0].revision == "abc123def456"  # pinned to the commit the Hub reported
    assert preview_dataset(path).num_rows == 3

    provenance = read_provenance(path)
    assert provenance is not None
    assert (provenance.repo_id, provenance.revision, provenance.license) == (
        "org/bakim-qa",
        "abc123def456",
        "apache-2.0",
    )
    assert (provenance.num_rows, provenance.file) == (3, path.name)
    assert not list((tmp_path / "data").glob("*.partial"))


@pytest.mark.parametrize("repo_id", ["../etc", "C:\\data", "org/name/extra", "-org/x"])
def test_bad_repository_ids_are_refused(tmp_path: Path, repo_id: str) -> None:
    def never(*_args: Any) -> Any:
        raise AssertionError("must not reach the network")

    with pytest.raises(TunehiveError) as info:
        fetch_dataset(DatasetRef(source="hf", ref=repo_id), tmp_path, loader=never, info=never)
    assert info.value.key == "dataset.hf_not_found"


def test_model_card_names_the_dataset_source(tmp_path: Path) -> None:
    from datetime import UTC, datetime

    from tunehive.core.assistants.project import Project
    from tunehive.core.assistants.versions import VersionRecord
    from tunehive.core.datasets.sources import FetchedDataset
    from tunehive.core.evaluation.report import EvalSummary
    from tunehive.core.export.model_card import render_model_card
    from tunehive.core.training.record import BaseModelRecord, DatasetRecord

    project = Project.init(tmp_path / "p", name="p", actor="u_1")
    assistant = project.create_assistant("Destek", actor="u_1", sink=lambda e: None)
    source = FetchedDataset(
        source="hf",
        repo_id="org/bakim-qa",
        config=None,
        split="train",
        revision="abc123",
        license="cc-by-4.0",
        num_rows=3,
        fetched_at=datetime.now(UTC),
        file="org--bakim-qa--train.parquet",
    )
    version = VersionRecord(
        version_id="v1",
        number=1,
        assistant_id=assistant.assistant_id,
        run_id="r1",
        previous_version_id=None,
        created_at=datetime.now(UTC),
        created_by="u_1",
        dataset=DatasetRecord(
            name="org--bakim-qa--train",
            format="instruction",
            version_id="sha256:x",
            template_id="instruction-v1",
            num_rows=3,
            source=source,
        ),
        split=None,
        base_model=BaseModelRecord(model_id="m", source="hf", revision=None, license="mit"),
        method="lora",
        adapter_sha256="0" * 64,
        validation_metrics={},
        eval_set_name="e",
        eval_set_hash="sha256:y",
        eval_report_sha256="1" * 64,
        eval_summary=EvalSummary(
            compared_with="base", improved=0, regressed=0, unchanged=1, variants={}
        ),
    )
    card = render_model_card(assistant, version, "adapter", None)
    assert (
        "- Dataset source: Hugging Face `org/bakim-qa` (train) at revision `abc123`, "
        "license cc-by-4.0" in card
    )
