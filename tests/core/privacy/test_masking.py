"""Masking profiles: nothing changes unless the profile says so; copies, never overwrites."""

import json
from pathlib import Path
from typing import Any

import pytest

from tunehive.core.assistants.project import Project
from tunehive.core.datasets.loading import read_jsonl
from tunehive.core.errors import TunehiveError
from tunehive.core.privacy.masking import (
    CustomDetector,
    MaskingProfile,
    Rule,
    is_masked_copy,
    list_maskings,
    list_profiles,
    load_profile,
    mask_rows,
    masking_for,
    partial,
    save_profile,
    scan_rows,
    write_masked_copy,
)
from tunehive.protocol.events import DatasetMasked, Event, parse_event

ACTOR = "u_test"
ROWS: list[dict[str, Any]] = [
    {
        "instruction": "Ayşe Yılmaz (ayse@firma.com) arıza bildirdi, tel 0532 123 45 67.",
        "output": "Ayşe Hanım'a ayse@firma.com üzerinden döndük.",
    },
    {"instruction": "Destek adresimiz destek@firma.com.", "output": "Tamam."},
    {"instruction": "Müşteri TC 10000000146 ile kayıtlı.", "output": "Kayıt silinmeli."},
    {
        "messages": [
            {"role": "user", "content": "Mehmet'e mehmet@ornek.org yaz."},
            {"role": "assistant", "content": "Yazdım: mehmet@ornek.org"},
        ]
    },
]


@pytest.fixture
def project(tmp_path: Path) -> Project:
    return Project.init(tmp_path / "proj", name="test", actor=ACTOR)


@pytest.fixture
def source(tmp_path: Path) -> Path:
    path = tmp_path / "destek.jsonl"
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in ROWS), encoding="utf-8")
    return path


def profile(**rules: str) -> MaskingProfile:
    return MaskingProfile(
        name="Destek",
        rules=[Rule(detector=k, action="mask", style=v) for k, v in rules.items()],  # type: ignore[arg-type]
    )


def test_a_scan_counts_and_changes_nothing() -> None:
    report = scan_rows(ROWS, MaskingProfile(name="scan", allow=["DESTEK@firma.com"]))
    email = report.get("email")
    assert (email.found, email.rows, email.allowed) == (4, 2, 1)
    assert email.examples[0].value == "ayse@firma.com"
    assert email.examples[0].before.endswith("Ayşe Yılmaz (")
    assert email.examples[2].field == "messages[0].content"
    assert report.get("id_number").found == 1
    assert report.columns == ["instruction", "output", "messages"]
    assert ROWS[0]["instruction"].startswith("Ayşe Yılmaz (ayse@")


def test_by_default_everything_is_kept() -> None:
    result = mask_rows(ROWS, MaskingProfile(name="empty"))
    assert result.rows == ROWS
    assert result.masked == {}


def test_numbered_stand_ins_are_the_same_for_the_same_value() -> None:
    result = mask_rows(ROWS, profile(email="pseudonym", phone="tag"))
    first, _, _, chat = result.rows
    assert first["instruction"] == "Ayşe Yılmaz ([EMAIL_1]) arıza bildirdi, tel [PHONE]."
    assert first["output"] == "Ayşe Hanım'a [EMAIL_1] üzerinden döndük."
    assert chat["messages"][1] == {"role": "assistant", "content": "Yazdım: [EMAIL_3]"}
    assert result.masked == {"email": 5, "phone": 1}


def test_allowed_values_columns_and_partial_hiding() -> None:
    chosen = MaskingProfile(
        name="Destek",
        rules=[Rule(detector="email", action="mask", style="partial")],
        columns=["output"],
        allow=["destek@firma.com"],
    )
    result = mask_rows(ROWS, chosen)
    assert result.rows[0]["instruction"] == ROWS[0]["instruction"]  # not a chosen column
    assert result.rows[0]["output"] == "Ayşe Hanım'a ay***@firma.com üzerinden döndük."
    assert partial("phone", "0532 123 45 67") == "**** *** ** 67"
    assert partial("names", "Ayşe") == "****"


def test_rows_can_be_left_out_and_own_words_masked() -> None:
    chosen = MaskingProfile(
        name="Destek",
        custom=[CustomDetector(name="kisi", words=["Ayşe Yılmaz", "Mehmet"])],
        rules=[
            Rule(detector="kisi", action="mask", style="pseudonym", tag="KİŞİ"),
            Rule(detector="id_number", action="remove_row"),
        ],
    )
    result = mask_rows(ROWS, chosen)
    assert len(result.rows) == 3
    assert result.removed_by == {"id_number": 1}
    assert result.rows[0]["instruction"].startswith("[KİŞİ_1] (ayse@firma.com)")
    assert result.rows[2]["messages"][0]["content"] == "[KİŞİ_2]'e mehmet@ornek.org yaz."


@pytest.mark.parametrize(
    ("bad", "key"),
    [
        (MaskingProfile(name="x", rules=[Rule(detector="nope")]), "privacy.unknown_detector"),
        (
            MaskingProfile(name="x", custom=[CustomDetector(name="email", words=["a"])]),
            "privacy.bad_detector_name",
        ),
        (
            MaskingProfile(name="x", custom=[CustomDetector(name="kod", pattern="(")]),
            "privacy.bad_pattern",
        ),
        (MaskingProfile(name="x", custom=[CustomDetector(name="kod")]), "privacy.pattern_or_words"),
        (
            MaskingProfile(name="x", rules=[Rule(detector="email", tag="E MAIL")]),
            "privacy.bad_tag",
        ),
    ],
)
def test_bad_profiles_are_explained(bad: MaskingProfile, key: str) -> None:
    with pytest.raises(TunehiveError) as info:
        scan_rows(ROWS, bad)
    assert info.value.key == key


def test_a_masked_copy_is_written_recorded_and_never_overwrites(
    project: Project, source: Path
) -> None:
    before = source.read_bytes()
    events: list[Event] = []
    chosen = profile(email="tag")
    first = write_masked_copy(
        project, source, chosen, ACTOR, assistant_id="destek", sink=events.append
    )
    second = write_masked_copy(project, source, chosen, ACTOR)
    assert source.read_bytes() == before
    assert (first.output_file, second.output_file) == (
        "destek-masked.jsonl",
        "destek-masked-2.jsonl",
    )
    rows = read_jsonl(project.root / "data" / first.output_file)
    assert rows[1]["instruction"] == "Destek adresimiz [EMAIL]."
    assert (first.rows_in, first.rows_out, first.masked) == (4, 4, {"email": 5})
    record_text = json.dumps([r.model_dump(mode="json") for r in list_maskings(project)])
    assert "ayse@firma.com" not in record_text
    found = masking_for(project, project.root / "data" / first.output_file)
    assert found is not None
    assert found.masking_id == first.masking_id
    assert masking_for(project, source) is None
    copy = project.root / "data" / first.output_file
    assert is_masked_copy(copy)
    assert not is_masked_copy(source)
    copy.write_text(copy.read_text("utf-8") + "\n", encoding="utf-8")
    assert not is_masked_copy(copy)  # changed since it was written
    event = parse_event(events[0].model_dump_json())
    assert isinstance(event, DatasetMasked)
    assert event.payload.masked == {"email": 5}
    assert "destek" not in event.payload.model_dump_json()


def test_custom_detectors_are_counted_together_in_the_event(project: Project, source: Path) -> None:
    events: list[Event] = []
    chosen = MaskingProfile(
        name="Gizli",
        custom=[CustomDetector(name="musteri_adi", words=["Mehmet"])],
        rules=[Rule(detector="musteri_adi", action="mask")],
    )
    record = write_masked_copy(project, source, chosen, ACTOR, assistant_id="a", sink=events.append)
    assert record.masked == {"musteri_adi": 1}
    event = events[0]
    assert isinstance(event, DatasetMasked)
    assert event.payload.masked == {"custom": 1}
    assert "musteri_adi" not in event.model_dump_json()


def test_profiles_are_saved_and_found_by_name(project: Project, tmp_path: Path) -> None:
    saved = save_profile(project, profile(email="partial"))
    assert saved.name == "destek.json"
    assert [p.name for p in list_profiles(project)] == ["Destek"]
    assert load_profile(project, "destek") == profile(email="partial")
    assert load_profile(None, str(saved)).name == "Destek"
    assert profile(email="tag").sha256() != profile(email="partial").sha256()
    with pytest.raises(TunehiveError) as missing:
        load_profile(project, "yok")
    assert missing.value.key == "privacy.profile_not_found"
