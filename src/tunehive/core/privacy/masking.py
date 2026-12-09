"""Masking personal data in a dataset, the way the project's masking profile says.

What is personal data, and what to do with it, depends on the project: a support
assistant should not learn customers' e-mail addresses, but an e-mail classifier
needs them. So nothing is masked unless the profile says so: every detector starts at
"keep", and the person chooses per detector to mask it (with a tag, a numbered
stand-in or a partly hidden value) or to leave out the rows that hold it.

The steps are: scan (count and show what was found, change nothing), then write a
masked copy into the project's ``data/`` folder. The source file is never changed.
Each masked copy gets a record in ``<project>/privacy/maskings/``: the profile, where
the data came from, and how many values of each kind were masked. Neither the record
nor the ``dataset.masked`` event holds the masked values.

Layout::

    privacy/profiles/<profile_id>.json    saved masking profiles
    privacy/maskings/<masking_id>.json    one record per masked copy
"""

import hashlib
import json
import re
import secrets
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from tunehive.core.assistants.project import Project, slugify
from tunehive.core.datasets.loading import read_rows
from tunehive.core.errors import TunehiveError
from tunehive.core.fileio import write_model_json
from tunehive.core.knowledge.documents import file_sha256
from tunehive.core.privacy.detectors import (
    BUILT_IN,
    DEFAULT_TAGS,
    EMAIL,
    FINDERS,
    Finder,
    Match,
    find_all,
    pattern_finder,
    word_finder,
)
from tunehive.protocol.events import DatasetMasked, DatasetMaskedPayload, Event, MaskedKind

PRIVACY_DIR = "privacy"
PROFILES_DIR = "profiles"
MASKINGS_DIR = "maskings"
DATA_DIR = "data"
CUSTOM = "custom"
"""The event's key for all of a profile's own detectors together (their names may say
too much about the data)."""
MAX_EXAMPLES = 5
CONTEXT_CHARS = 40
MAX_PATTERN_CHARS = 500
MAX_WORDS = 10_000
NAME = re.compile(r"^[a-z][a-z0-9_]{0,39}$")
TAG = re.compile(r"^[\w-]{1,30}$")
PROFILE_ID = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")
MASKING_ID = re.compile(r"^m[\w-]{1,63}$", re.ASCII)

Action = Literal["keep", "mask", "remove_row"]
Style = Literal["tag", "pseudonym", "partial"]


class Rule(BaseModel):
    """What to do with what one detector finds."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    detector: str
    action: Action = "keep"
    style: Style = "tag"
    tag: str | None = None
    """The stand-in's name, as in ``[EMAIL]``; the detector's default when not set."""


class CustomDetector(BaseModel):
    """A project's own detector: a regular expression or a list of words."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    pattern: str | None = Field(default=None, max_length=MAX_PATTERN_CHARS)
    words: list[str] = Field(default_factory=list, max_length=MAX_WORDS)


class MaskingProfile(BaseModel):
    """A project's decisions about personal data, saved to be used again."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    format_version: Literal[1] = 1
    name: str = Field(min_length=1, max_length=80)
    rules: list[Rule] = Field(default_factory=list)
    custom: list[CustomDetector] = Field(default_factory=list)
    columns: list[str] | None = None
    """Top-level columns to look in; ``None`` looks in every text."""
    allow: list[str] = Field(default_factory=list, max_length=MAX_WORDS)
    """Values never masked (compared without case), such as the company's own address."""

    def detectors(self) -> list[str]:
        return [c.name for c in self.custom] + list(BUILT_IN)

    def rule(self, detector: str) -> Rule:
        for rule in self.rules:
            if rule.detector == detector:
                return rule
        return Rule(detector=detector)

    def tag(self, detector: str) -> str:
        return self.rule(detector).tag or DEFAULT_TAGS.get(detector, detector.upper())

    def sha256(self) -> str:
        canonical = json.dumps(self.model_dump(mode="json"), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def check_profile(profile: MaskingProfile) -> None:
    """Raise a plain-language error for a profile that cannot be used."""
    names = set(BUILT_IN)
    for custom in profile.custom:
        if not NAME.fullmatch(custom.name) or custom.name in names:
            raise TunehiveError("privacy.bad_detector_name", name=custom.name)
        names.add(custom.name)
        if (custom.pattern is None) == (not custom.words):
            raise TunehiveError("privacy.pattern_or_words", name=custom.name)
        if custom.pattern is not None:
            try:
                re.compile(custom.pattern)
            except re.error as exc:
                raise TunehiveError("privacy.bad_pattern", name=custom.name) from exc
    for rule in profile.rules:
        if rule.detector not in names:
            raise TunehiveError("privacy.unknown_detector", name=rule.detector)
        if rule.tag is not None and not TAG.fullmatch(rule.tag):
            raise TunehiveError("privacy.bad_tag", tag=rule.tag)


def _finders(profile: MaskingProfile) -> list[tuple[str, Finder]]:
    """The profile's own patterns first (the person asked for them), then the built-in
    detectors, then word lists (so a name inside an e-mail address stays part of it)."""
    patterns: list[tuple[str, Finder]] = []
    words: list[tuple[str, Finder]] = []
    for custom in profile.custom:
        if custom.pattern:
            patterns.append((custom.name, pattern_finder(custom.pattern)))
        elif (finder := word_finder(custom.words)) is not None:
            words.append((custom.name, finder))
    return [*patterns, *((name, FINDERS[name]) for name in BUILT_IN), *words]


# --- walking the rows ---------------------------------------------------------------------


def _texts(value: Any, path: str) -> Iterator[tuple[str, str]]:
    """Every string inside a value, with where it is (``messages[1].content``)."""
    if isinstance(value, str):
        yield path, value
    elif isinstance(value, dict):
        for key, inner in value.items():
            yield from _texts(inner, f"{path}.{key}")
    elif isinstance(value, list):
        for index, inner in enumerate(value):
            yield from _texts(inner, f"{path}[{index}]")


def _replace_texts(value: Any, replace: Callable[[str], str]) -> Any:
    if isinstance(value, str):
        return replace(value)
    if isinstance(value, dict):
        return {key: _replace_texts(inner, replace) for key, inner in value.items()}
    if isinstance(value, list):
        return [_replace_texts(inner, replace) for inner in value]
    return value


def _in_scope(profile: MaskingProfile, column: str) -> bool:
    return profile.columns is None or column in profile.columns


class _Finder:
    def __init__(self, profile: MaskingProfile) -> None:
        self.finders = _finders(profile)
        self.allowed = {value.strip().casefold() for value in profile.allow if value.strip()}

    def find(self, text: str) -> tuple[list[Match], list[Match]]:
        """The matches to act on, and the allowed ones."""
        kept: list[Match] = []
        allowed: list[Match] = []
        for match in find_all(text, self.finders):
            (allowed if match.value.strip().casefold() in self.allowed else kept).append(match)
        return kept, allowed


# --- scanning -----------------------------------------------------------------------------


class Example(BaseModel):
    """One finding with a little text around it. Shown to the person, never stored."""

    model_config = ConfigDict(frozen=True)

    row: int
    field: str
    value: str
    before: str
    after: str


class DetectorScan(BaseModel):
    model_config = ConfigDict(frozen=True)

    detector: str
    found: int = 0
    rows: int = 0
    allowed: int = 0
    examples: list[Example] = Field(default_factory=list)


class ScanReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    rows: int
    columns: list[str]
    detectors: list[DetectorScan]

    def get(self, detector: str) -> DetectorScan:
        for scan in self.detectors:
            if scan.detector == detector:
                return scan
        return DetectorScan(detector=detector)


def _context(text: str, match: Match) -> tuple[str, str]:
    before = text[max(0, match.start - CONTEXT_CHARS) : match.start]
    after = text[match.end : match.end + CONTEXT_CHARS]
    return " ".join(before.split()), " ".join(after.split())


def scan_rows(rows: Sequence[dict[str, Any]], profile: MaskingProfile) -> ScanReport:
    """Count what every detector finds; change nothing."""
    check_profile(profile)
    finder = _Finder(profile)
    found: Counter[str] = Counter()
    rows_with: Counter[str] = Counter()
    allowed: Counter[str] = Counter()
    examples: dict[str, list[Example]] = {}
    columns: dict[str, None] = {}
    for index, row in enumerate(rows):
        seen: set[str] = set()
        columns.update(dict.fromkeys(row))
        for field, text in _row_texts(profile, row):
            matches, skipped = finder.find(text)
            allowed.update(m.detector for m in skipped)
            for match in matches:
                found[match.detector] += 1
                seen.add(match.detector)
                kept = examples.setdefault(match.detector, [])
                if len(kept) < MAX_EXAMPLES:
                    before, after = _context(text, match)
                    kept.append(
                        Example(
                            row=index, field=field, value=match.value, before=before, after=after
                        )
                    )
        rows_with.update(seen)
    scans = [
        DetectorScan(
            detector=name,
            found=found[name],
            rows=rows_with[name],
            allowed=allowed[name],
            examples=examples.get(name, []),
        )
        for name in profile.detectors()
    ]
    return ScanReport(rows=len(rows), columns=list(columns), detectors=scans)


def _row_texts(profile: MaskingProfile, row: dict[str, Any]) -> Iterator[tuple[str, str]]:
    for column, value in row.items():
        if _in_scope(profile, column):
            yield from _texts(value, column)


QUICK_CHECK_ROWS = 5000
"""Rows a quick check looks at: enough to notice personal data, fast on any file."""


class PersonalDataCheck(BaseModel):
    """What the built-in detectors find in the first rows of a dataset, as counts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rows_checked: int
    rows_with: int
    """Rows holding at least one finding."""
    found: dict[str, int]
    masked_copy: bool = False
    """The file is a masked copy Tunehive wrote: what is left was chosen to be kept."""

    @property
    def total(self) -> int:
        return sum(self.found.values())


def quick_check(
    rows: Sequence[dict[str, Any]], *, max_rows: int = QUICK_CHECK_ROWS, masked_copy: bool = False
) -> PersonalDataCheck:
    """Count personal data in the first ``max_rows`` rows with the built-in detectors."""
    finder = _Finder(MaskingProfile(name="check"))
    found: Counter[str] = Counter()
    rows_with = 0
    checked = rows[:max_rows]
    for row in checked:
        matches = [m for _f, text in _texts(row, "") for m in finder.find(text)[0]]
        found.update(m.detector for m in matches)
        rows_with += bool(matches)
    return PersonalDataCheck(
        rows_checked=len(checked), rows_with=rows_with, found=dict(found), masked_copy=masked_copy
    )


# --- masking ------------------------------------------------------------------------------


class MaskedRows(BaseModel):
    model_config = ConfigDict(frozen=True)

    rows: list[dict[str, Any]]
    masked: dict[str, int]
    """Values masked, per detector."""
    removed_by: dict[str, int]
    """Rows left out, per detector that caused it (a row counts once, for the first)."""


def partial(detector: str, value: str) -> str:
    """Hide most of a value: ``ah***@firma.com``, ``***********67``, ``A****``."""
    if detector == EMAIL and "@" in value:
        local, domain = value.split("@", 1)
        return f"{local[:2]}***@{domain}"
    if len(value) <= 4:
        return "*" * len(value)
    if detector in BUILT_IN:
        shown = 2
        hidden = "".join("*" if c.isalnum() else c for c in value[:-shown])
        return hidden + value[-shown:]
    return value[:1] + "*" * max(len(value) - 1, 1)


class _Masker:
    def __init__(self, profile: MaskingProfile) -> None:
        self.profile = profile
        self.numbers: dict[tuple[str, str], int] = {}
        self.next_number: Counter[str] = Counter()

    def stand_in(self, match: Match) -> str:
        rule = self.profile.rule(match.detector)
        tag = self.profile.tag(match.detector)
        if rule.style == "partial":
            return partial(match.detector, match.value)
        if rule.style == "pseudonym":
            key = (tag, _normalized(match.value))
            if key not in self.numbers:
                self.next_number[tag] += 1
                self.numbers[key] = self.next_number[tag]
            return f"[{tag}_{self.numbers[key]}]"
        return f"[{tag}]"


def _normalized(value: str) -> str:
    compact = value.replace(" ", "").replace("-", "").replace(".", "")
    return compact.casefold() if not compact.isdigit() else compact


class TextMasker:
    """Applies a profile to one text after another, with one set of numbered stand-ins:
    ``[EMAIL_3]`` is the same value wherever it appears, so who wrote to whom stays
    readable. Counts what it masked, per detector."""

    def __init__(self, profile: MaskingProfile) -> None:
        check_profile(profile)
        self.profile = profile
        self._finder = _Finder(profile)
        self._masker = _Masker(profile)
        self.masked: Counter[str] = Counter()

    def removing(self, texts: Iterable[str]) -> str | None:
        """The first detector whose finding means leaving these texts out, if any."""
        for text in texts:
            for match in self._finder.find(text)[0]:
                if self.profile.rule(match.detector).action == "remove_row":
                    return match.detector
        return None

    def mask(self, text: str, *, count: bool = True) -> str:
        parts: list[str] = []
        last = 0
        for match in self._finder.find(text)[0]:
            if self.profile.rule(match.detector).action != "mask":
                continue
            parts.append(text[last : match.start])
            parts.append(self._masker.stand_in(match))
            if count:
                self.masked[match.detector] += 1
            last = match.end
        parts.append(text[last:])
        return "".join(parts)


def mask_rows(rows: Sequence[dict[str, Any]], profile: MaskingProfile) -> MaskedRows:
    """The rows with the profile applied. Numbered stand-ins (``[EMAIL_3]``) are the
    same for the same value everywhere in the file, so who wrote to whom stays readable."""
    masker = TextMasker(profile)
    removed_by: Counter[str] = Counter()
    out: list[dict[str, Any]] = []
    for row in rows:
        removing = masker.removing(text for _field, text in _row_texts(profile, row))
        if removing is not None:
            removed_by[removing] += 1
            continue
        out.append(
            {
                column: _replace_texts(value, masker.mask) if _in_scope(profile, column) else value
                for column, value in row.items()
            }
        )
    return MaskedRows(rows=out, masked=dict(masker.masked), removed_by=dict(removed_by))


# --- masked copies and their records ------------------------------------------------------


class MaskingRecord(BaseModel):
    """How a masked copy was made. Holds counts, never the masked values."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    format_version: Literal[1] = 1
    masking_id: str
    created_at: AwareDatetime
    created_by: str
    source_name: str
    source_sha256: str
    output_file: str
    """The masked copy's name in the project's ``data/`` folder."""
    output_sha256: str
    profile: MaskingProfile
    profile_sha256: str
    rows_in: int
    rows_out: int
    masked: dict[str, int]
    removed_by: dict[str, int]

    @property
    def removed_rows(self) -> int:
        return sum(self.removed_by.values())


def privacy_root(project: Project) -> Path:
    return project.root / PRIVACY_DIR


def _free_path(folder: Path, stem: str) -> Path:
    path = folder / f"{stem}.jsonl"
    number = 2
    while path.exists():
        path = folder / f"{stem}-{number}.jsonl"
        number += 1
    return path


def write_masked_copy(
    project: Project,
    source: Path,
    profile: MaskingProfile,
    actor: str,
    *,
    assistant_id: str | None = None,
    sink: Callable[[Event], None] | None = None,
) -> MaskingRecord:
    """Mask ``source`` into a new JSONL file in ``data/`` and record how.

    The source file is never changed, and an earlier masked copy is never overwritten.
    With an assistant and a sink, a ``dataset.masked`` event (counts only) is recorded.
    """
    source_sha256 = file_sha256(source)
    rows = read_rows(source)
    result = mask_rows(rows, profile)
    data = project.root / DATA_DIR
    data.mkdir(parents=True, exist_ok=True)
    output = _free_path(data, f"{source.stem}-masked")
    staging = output.with_suffix(".jsonl.new")
    with staging.open("w", encoding="utf-8", newline="\n") as handle:
        for row in result.rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    staging.replace(output)
    now = datetime.now(UTC)
    record = MaskingRecord(
        masking_id=f"m{now.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}",
        created_at=now,
        created_by=actor,
        source_name=source.name,
        source_sha256=source_sha256,
        output_file=output.name,
        output_sha256=file_sha256(output),
        profile=profile,
        profile_sha256=profile.sha256(),
        rows_in=len(rows),
        rows_out=len(result.rows),
        masked=result.masked,
        removed_by=result.removed_by,
    )
    write_model_json(privacy_root(project) / MASKINGS_DIR / f"{record.masking_id}.json", record)
    if assistant_id is not None and sink is not None:
        sink(masked_event(record, actor, assistant_id))
    return record


def _event_counts(counts: dict[str, int]) -> dict[MaskedKind, int]:
    """Built-in detectors by name; a profile's own ones added up as ``custom``."""
    out: Counter[MaskedKind] = Counter()
    for name, count in counts.items():
        out[cast(MaskedKind, name if name in BUILT_IN else CUSTOM)] += count
    return dict(out)


def masked_event(record: MaskingRecord, actor: str, assistant_id: str) -> DatasetMasked:
    return DatasetMasked(
        actor=actor,
        assistant_id=assistant_id,
        payload=DatasetMaskedPayload(
            masking_id=record.masking_id,
            profile_sha256=record.profile_sha256,
            rows_in=record.rows_in,
            rows_out=record.rows_out,
            masked=_event_counts(record.masked),
            removed_rows=_event_counts(record.removed_by),
        ),
    )


def list_maskings(project: Project) -> list[MaskingRecord]:
    """Every masked copy's record, newest first."""
    return _records_in(privacy_root(project) / MASKINGS_DIR)


def is_masked_copy(path: Path) -> bool:
    """Whether ``path`` is a masked copy in a project's ``data/`` folder, unchanged since
    it was written (found without opening the project)."""
    if path.parent.name != DATA_DIR or not path.is_file():
        return False
    records = _records_in(path.parent.parent / PRIVACY_DIR / MASKINGS_DIR)
    if not any(r.output_file == path.name for r in records):
        return False
    digest = file_sha256(path)
    return any(r.output_file == path.name and r.output_sha256 == digest for r in records)


def _records_in(folder: Path) -> list[MaskingRecord]:
    if not folder.is_dir():
        return []
    records = [
        MaskingRecord.model_validate_json(path.read_text("utf-8"))
        for path in folder.glob("m*.json")
        if MASKING_ID.fullmatch(path.stem)
    ]
    return sorted(records, key=lambda r: r.created_at, reverse=True)


def masking_for(project: Project, path: Path) -> MaskingRecord | None:
    """The record of the masked copy ``path`` is, if it is one and was not changed since."""
    if not path.is_file():
        return None
    digest = file_sha256(path)
    matching = [r for r in list_maskings(project) if r.output_sha256 == digest]
    return next((r for r in matching if r.output_file == path.name), None) or next(
        iter(matching), None
    )


# --- saved profiles -----------------------------------------------------------------------


def profile_id(name: str) -> str:
    return slugify(name)


def save_profile(project: Project, profile: MaskingProfile) -> Path:
    check_profile(profile)
    path = privacy_root(project) / PROFILES_DIR / f"{profile_id(profile.name)}.json"
    write_model_json(path, profile)
    return path


def list_profiles(project: Project) -> list[MaskingProfile]:
    folder = privacy_root(project) / PROFILES_DIR
    if not folder.is_dir():
        return []
    return sorted(
        (
            MaskingProfile.model_validate_json(path.read_text("utf-8"))
            for path in folder.glob("*.json")
            if PROFILE_ID.fullmatch(path.stem)
        ),
        key=lambda p: p.name.casefold(),
    )


def load_profile(project: Project | None, name_or_path: str) -> MaskingProfile:
    """A saved profile by name, or a profile file."""
    path = Path(name_or_path)
    if path.suffix == ".json" and path.is_file():
        return MaskingProfile.model_validate_json(path.read_text("utf-8"))
    if project is not None:
        wanted = profile_id(name_or_path)
        for profile in list_profiles(project):
            if profile_id(profile.name) == wanted:
                return profile
    raise TunehiveError("privacy.profile_not_found", name=name_or_path)
