"""Labeling: mixed files, label sets, history, suggestions and export."""

import hashlib
import json
import re
from collections.abc import Sequence
from pathlib import Path

import pytest

from tunehive.core.assistants.project import Project
from tunehive.core.datasets.loading import read_jsonl
from tunehive.core.errors import TunehiveError
from tunehive.core.evaluation.evalset import load_eval_set
from tunehive.core.labeling.store import (
    FROM_FILE,
    create_labeling,
    list_labelings,
    open_labeling,
)
from tunehive.core.labeling.suggest import export_labels, suggest_labels

ACTOR = "u_test"
ROWS = [
    {"metin": "Kargo gecikti, paket gelmedi.", "etiket": "şikayet"},
    {"metin": "Ürün harika, çok memnunum.", "etiket": "övgü"},
    {"metin": "Paket hâlâ kargoda bekliyor.", "etiket": ""},
    {"metin": "Harika hizmet, memnunum.", "etiket": None},
    {"metin": "", "etiket": "şikayet"},
]


def words_embed(texts: Sequence[str]) -> list[list[float]]:
    vectors = []
    for text in texts:
        vector = [0.0] * 32
        for word in re.findall(r"\w+", text.casefold()):
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % 32] += 1.0
        vectors.append(vector)
    return vectors


@pytest.fixture
def project(tmp_path: Path) -> Project:
    return Project.init(tmp_path / "proj", name="test", actor=ACTOR)


@pytest.fixture
def source(tmp_path: Path) -> Path:
    path = tmp_path / "yorumlar.jsonl"
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in ROWS), encoding="utf-8")
    return path


def test_a_mixed_file_keeps_its_labels_and_leaves_the_rest_to_label(
    project: Project, source: Path
) -> None:
    labeling = create_labeling(project, source, ACTOR, labels=["soru"])
    record = labeling.record
    assert (record.text_column, record.label_column) == ("metin", "etiket")
    assert record.label_names() == ["soru", "şikayet", "övgü"]
    assert len(labeling.items) == 4  # the row without text is left out
    assert labeling.labeled() == 2
    assert {i.labeled_by for i in labeling.items if i.label} == {FROM_FILE}
    assert labeling.counts() == {"soru": 0, "şikayet": 1, "övgü": 1}
    assert [r.labeling_id for r in list_labelings(project)] == [record.labeling_id]


def test_labeling_records_who_changed_what(project: Project, source: Path) -> None:
    labeling = create_labeling(project, source, ACTOR)
    assert labeling.set_label({2}, "şikayet", "u_ayse") == 1
    assert labeling.set_label({2}, "şikayet", "u_ayse") == 0  # nothing changed
    labeling.set_label({1}, None, "u_ayse")
    again = open_labeling(project, labeling.record.labeling_id)
    by_id = {item.id: item for item in again.items}
    assert (by_id[2].label, by_id[2].labeled_by) == ("şikayet", "u_ayse")
    assert by_id[1].label is None
    history = again.history()
    assert [(c.item, c.before, c.after, c.by) for c in history] == [
        (2, None, "şikayet", "u_ayse"),
        (1, "övgü", None, "u_ayse"),
    ]
    with pytest.raises(TunehiveError) as unknown:
        labeling.set_label({3}, "yok", ACTOR)
    assert unknown.value.key == "labeling.unknown_label"


def test_the_label_set_can_grow_and_change(project: Project, source: Path) -> None:
    labeling = create_labeling(project, source, ACTOR)
    labeling.add_label("  iade   talebi ", "Geri ödeme isteyenler")
    assert labeling.record.labels[-1].name == "iade talebi"
    for bad, key in (("şikayet", "labeling.label_exists"), ("   ", "labeling.empty_label")):
        with pytest.raises(TunehiveError) as info:
            labeling.add_label(bad)
        assert info.value.key == key
    labeling.rename_label("övgü", "olumlu", ACTOR)
    labeling.merge_labels("şikayet", "olumlu", ACTOR)
    assert labeling.record.label_names() == ["olumlu", "iade talebi"]
    assert labeling.counts() == {"olumlu": 2, "iade talebi": 0}
    labeling.delete_label("olumlu", ACTOR)
    assert labeling.labeled() == 0
    reasons = [c.reason for c in labeling.history()]
    assert reasons == ["rename", "merge", "delete", "delete"]


def test_suggestions_follow_the_closest_labeled_examples(project: Project, source: Path) -> None:
    labeling = create_labeling(project, source, ACTOR)
    assert suggest_labels(labeling, words_embed) == 2
    by_id = {item.id: item for item in labeling.items}
    assert by_id[2].suggestion == "şikayet"  # "paket", "kargo"
    assert by_id[3].suggestion == "övgü"  # "harika", "memnunum"
    confidence = by_id[2].confidence
    assert confidence is not None
    assert 0 <= confidence <= 1
    first = labeling.next_items(1)[0]
    assert first.confidence == min(i.confidence or 0 for i in labeling.items if i.label is None)


def test_one_label_gives_no_suggestions(project: Project, source: Path) -> None:
    labeling = create_labeling(project, source, ACTOR)
    labeling.delete_label("övgü", ACTOR)
    assert suggest_labels(labeling, words_embed) == 0
    assert all(item.suggestion is None for item in labeling.items)


def test_export_trains_on_some_labels_and_tests_on_the_rest(project: Project, source: Path) -> None:
    labeling = create_labeling(project, source, ACTOR)
    labeling.set_label({1, 0}, None, ACTOR)
    with pytest.raises(TunehiveError) as nothing:
        export_labels(project, labeling)
    assert nothing.value.key == "labeling.nothing_labeled"
    labeling.set_label({0, 2}, "şikayet", ACTOR)
    labeling.set_label({1, 3}, "övgü", ACTOR)
    exported = export_labels(project, labeling, eval_share=0.5)
    assert exported.train_rows + exported.eval_rows == 4
    assert exported.train_rows >= 1
    rows = read_jsonl(exported.train_path)
    assert all(row["output"] in ("şikayet", "övgü") for row in rows)
    assert all("Labels: şikayet, övgü" in str(row["instruction"]) for row in rows)
    if exported.eval_path is not None:
        items = load_eval_set(exported.eval_path).items
        assert {item.check for item in items} == {"exact"}
    assert exported.train_path.parent == project.root / "data"


def test_columns_must_hold_text(project: Project, tmp_path: Path) -> None:
    numbers = tmp_path / "sayilar.jsonl"
    numbers.write_text('{"id": 1}\n{"id": 2}\n', encoding="utf-8")
    with pytest.raises(TunehiveError) as info:
        create_labeling(project, numbers, ACTOR)
    assert info.value.key == "labeling.no_text_column"
    with pytest.raises(TunehiveError) as missing:
        open_labeling(project, "../escape")
    assert missing.value.key == "labeling.not_found"
