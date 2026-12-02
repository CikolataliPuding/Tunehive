"""Reviewing and fixing a dataset without touching the original file."""

import json
from pathlib import Path

import pytest

from tunehive.core.datasets.editing import DatasetEditor, read_edit_record
from tunehive.core.datasets.loading import read_rows
from tunehive.core.errors import TunehiveError

ROWS = [
    {"instruction": "Basınç kaç bar?", "input": "", "output": "En fazla 10 bar."},
    {"instruction": "basınç kaç   BAR?", "input": "", "output": "10 bar."},  # same question
    {"instruction": "Yağ filtresi?", "input": "", "output": ""},  # empty answer
    {"instruction": "Valf testi?", "input": "", "output": "Ok"},  # very short
    {"instruction": "Kayış?", "input": "", "output": "kayış?"},  # repeats the question
    {"instruction": "Uzun", "input": "x" * 7000, "output": "Bir cevap."},  # very long
]


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    path = tmp_path / "bakim.jsonl"
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in ROWS), encoding="utf-8")
    return path


def test_likely_problems_are_found(dataset: Path) -> None:
    editor = DatasetEditor.open(dataset)
    assert editor.format == "instruction"
    issues = editor.issues()
    assert issues[0] == ["duplicate"] and issues[1] == ["duplicate"]
    assert issues[2] == ["empty"]
    assert issues[3] == ["short_answer"]
    assert issues[4] == ["repeats_question"]
    assert issues[5] == ["too_long"]


def test_fixes_are_saved_as_a_new_file_with_a_record(dataset: Path) -> None:
    original = dataset.read_bytes()
    editor = DatasetEditor.open(dataset)
    editor.update(2, {"instruction": "Yağ filtresi ne zaman değişir?", "output": "2000 saatte."})
    assert editor.remove_duplicates() == 1
    editor.delete(5)
    added = editor.add({"instruction": "Hava filtresi?", "output": "500 saatte temizlenir."})
    editor.set_label(added.row_id, "reviewed", True)
    target = editor.suggested_target()
    assert target.name == "bakim-edited.jsonl"
    record = editor.save(target, actor="u_1")

    assert dataset.read_bytes() == original  # the original never changes
    saved = read_rows(target)
    assert [r["instruction"] for r in saved] == [
        "Basınç kaç bar?",
        "Yağ filtresi ne zaman değişir?",
        "Valf testi?",
        "Kayış?",
        "Hava filtresi?",
    ]
    assert (record.rows_before, record.rows_after) == (6, 5)
    assert (record.changed, record.added, record.removed) == (1, 1, 2)
    assert record.labels == {"5": ["reviewed"]}
    assert read_edit_record(target) == record
    assert editor.suggested_target().name == "bakim-edited-2.jsonl"


def test_saving_checks_what_training_would_refuse(dataset: Path, tmp_path: Path) -> None:
    editor = DatasetEditor.open(dataset)
    with pytest.raises(TunehiveError) as empty_answer:
        editor.save(tmp_path / "out.jsonl", actor="u_1")  # row 3 still has no answer
    assert empty_answer.value.key == "dataset.missing_column"
    assert not (tmp_path / "out.jsonl").exists()
    with pytest.raises(TunehiveError) as same:
        editor.save(dataset, actor="u_1")
    assert same.value.key == "editor.same_file"
    for row in editor.live_rows():
        editor.delete(row.row_id)
    with pytest.raises(TunehiveError) as nothing:
        editor.save(tmp_path / "out.jsonl", actor="u_1")
    assert nothing.value.key == "dataset.empty"


def test_chat_conversations_and_feedback_rows(tmp_path: Path) -> None:
    path = tmp_path / "sohbet.jsonl"
    conversation = {
        "messages": [
            {"role": "user", "content": "Kayış nasıl kontrol edilir?"},
            {"role": "assistant", "content": "Gerginliğine bakılır."},
        ]
    }
    path.write_text(json.dumps(conversation, ensure_ascii=False), encoding="utf-8")
    editor = DatasetEditor.open(path)
    assert editor.format == "chat"
    row = editor.add_question("Valf ne zaman test edilir?", "Bilmiyorum.", note="👎 Mehmet")
    assert row.labels == {"from_feedback", "needs_fix"}
    assert editor.question(row) == "Valf ne zaman test edilir?"
    assert editor.issues() == {}
    editor.update(
        row.row_id,
        {"messages": [{"role": "user", "content": "Valf?"}, {"role": "assistant", "content": ""}]},
    )
    assert editor.issues()[row.row_id] == ["empty"]
    assert editor.remove_empty() == 1
    assert editor.summary()["from_feedback"] == 0


def test_mapped_columns_are_edited_in_tunehive_names(tmp_path: Path) -> None:
    path = tmp_path / "qa.csv"
    path.write_text("question,answer\nBasınç?,10 bar\n", encoding="utf-8")
    editor = DatasetEditor.open(path)
    assert editor.rows[0].data == {"instruction": "Basınç?", "input": "", "output": "10 bar"}
