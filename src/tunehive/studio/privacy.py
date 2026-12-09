"""Finding and masking personal data in a dataset or an assistant's documents, the way
the project decides.

Nothing is masked until the person chooses it: every kind starts at "keep". A scan
counts what each detector finds and shows a few examples (here only: never stored).
For a dataset, "Write masked copy" writes a new file into the project's data folder and
records how; the source file never changes. For documents, "Mask in the documents"
makes the next indexing mask the passages; the document copies never change. The
choices can be saved as a profile and used again.
"""

from collections.abc import Callable, Sequence
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from shiboken6 import isValid

from tunehive.core.privacy.detectors import (
    CARD,
    DEFAULT_TAGS,
    EMAIL,
    IBAN,
    ID_NUMBER,
    IP,
    PHONE,
    URL,
)
from tunehive.core.privacy.masking import (
    Action,
    CustomDetector,
    Example,
    MaskingProfile,
    MaskingRecord,
    Rule,
    ScanReport,
    Style,
    check_profile,
)
from tunehive.studio import text
from tunehive.studio.pages import fit_height, make_table, section_layout
from tunehive.studio.tasks import run_in_background
from tunehive.studio.theme import COLORS
from tunehive.studio.widgets import Card, fit_to_screen, label

WORDS = "own_words"
PATTERN = "own_pattern"
ACTIONS: tuple[Action, ...] = ("keep", "mask", "remove_row")
STYLES: tuple[Style, ...] = ("tag", "pseudonym", "partial")
NEW_PROFILE = "__new"
COLUMN_KIND, COLUMN_FOUND, COLUMN_ROWS, COLUMN_ACTION, COLUMN_STYLE = range(5)

Scan = Callable[[MaskingProfile], ScanReport]
Apply = Callable[[MaskingProfile], MaskingRecord]
Save = Callable[[MaskingProfile], None]
SetDocumentsMasking = Callable[[MaskingProfile | None], None]


class PrivacyDialog(QDialog):
    masked = Signal(object)
    """The masked copy's ``Path``, to use as the dataset."""
    documents_masking_changed = Signal()
    """The documents' masking profile was set or removed: the index is out of date."""

    def __init__(
        self,
        name: str,
        columns: Sequence[str],
        profiles: Sequence[MaskingProfile],
        scan: Scan,
        apply: Apply | None,
        save: Save,
        output_folder: Path | None,
        parent: QWidget | None = None,
        *,
        documents_masking: SetDocumentsMasking | None = None,
        current: MaskingProfile | None = None,
    ) -> None:
        """With ``documents_masking`` the dialog is for an assistant's documents (no
        columns; the choices become the documents' masking profile, ``current``)."""
        super().__init__(parent)
        self.scan_fn, self.apply_fn, self.save_fn = scan, apply, save
        self.documents_fn = documents_masking
        self.for_documents = documents_masking is not None
        self.output_folder = output_folder
        self.profiles = list(profiles)
        self.report: ScanReport | None = None
        self.choices: dict[str, tuple[Action, Style]] = {}
        self.setWindowTitle(self.tr("Personal data in %1").replace("%1", name))
        fit_to_screen(self, 960, 820)
        outer = QVBoxLayout(self)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        layout = section_layout(body)
        layout.setSpacing(12)
        scroll.setWidget(body)
        outer.addWidget(scroll)

        intro = (
            self.tr(
                "What counts as personal data depends on the project, so nothing is masked "
                "until you choose it. Scan first: it only counts and shows examples. The "
                "passages are masked from the next indexing on, so the assistant never sees, "
                "quotes or writes questions about those values; the documents themselves "
                "never change."
            )
            if self.for_documents
            else self.tr(
                "What counts as personal data depends on the project, so nothing is masked "
                "until you choose it. Scan first: it only counts and shows examples. The "
                "file itself never changes; a masked copy goes into the project's data "
                "folder."
            )
        )
        layout.addWidget(label(intro, "Secondary", word_wrap=True))

        profile_row = QHBoxLayout()
        profile_row.addWidget(label(self.tr("Profile")))
        self.profile_choice = QComboBox()
        self.profile_choice.addItem(self.tr("New profile"), NEW_PROFILE)
        for profile in self.profiles:
            self.profile_choice.addItem(profile.name, profile.name)
        profile_row.addWidget(self.profile_choice)
        profile_row.addWidget(label(self.tr("Name")))
        self.profile_name = QLineEdit()
        self.profile_name.setPlaceholderText(self.tr("For example: Support tickets"))
        profile_row.addWidget(self.profile_name, 1)
        layout.addLayout(profile_row)

        look = Card()
        look.body.addWidget(label(self.tr("Where and what to look for"), "CardTitle"))
        columns_label = label(self.tr("Columns"), "CardLabel")
        look.body.addWidget(columns_label)
        self.columns = QListWidget()
        self.columns.setMaximumHeight(84)
        for column in columns:
            item = QListWidgetItem(column)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked)
            self.columns.addItem(item)
        look.body.addWidget(self.columns)
        columns_label.setVisible(not self.for_documents)
        self.columns.setVisible(not self.for_documents)
        look.body.addWidget(
            label(self.tr("Your own words: names, customer codes, one per line"), "CardLabel")
        )
        words_row = QHBoxLayout()
        self.words = QPlainTextEdit()
        self.words.setMaximumHeight(90)
        words_row.addWidget(self.words, 1)
        self.words_tag = QLineEdit("NAME")
        self.words_tag.setMaximumWidth(140)
        self.words_tag.setToolTip(self.tr("The stand-in's name, as in [NAME]"))
        words_row.addWidget(self.words_tag)
        look.body.addLayout(words_row)
        look.body.addWidget(label(self.tr("Your own pattern (a regular expression)"), "CardLabel"))
        pattern_row = QHBoxLayout()
        self.pattern = QLineEdit()
        self.pattern.setPlaceholderText(self.tr("For example: ORD-[0-9]{6}"))
        pattern_row.addWidget(self.pattern, 1)
        self.pattern_tag = QLineEdit("CODE")
        self.pattern_tag.setMaximumWidth(140)
        self.pattern_tag.setToolTip(self.tr("The stand-in's name, as in [CODE]"))
        pattern_row.addWidget(self.pattern_tag)
        look.body.addLayout(pattern_row)
        look.body.addWidget(
            label(
                self.tr("Never mask these values, one per line (such as your own address)"),
                "CardLabel",
            )
        )
        self.allow = QPlainTextEdit()
        self.allow.setMaximumHeight(70)
        look.body.addWidget(self.allow)
        scan_row = QHBoxLayout()
        scan_row.addStretch(1)
        self.scan = QPushButton(self.tr("Scan"))
        self.scan.setObjectName("Primary")
        scan_row.addWidget(self.scan)
        look.body.addLayout(scan_row)
        layout.addWidget(look)

        found = Card()
        found.body.addWidget(label(self.tr("What was found and what to do with it"), "CardTitle"))
        self.summary = label(self.tr("Not scanned yet."), "Secondary", word_wrap=True)
        found.body.addWidget(self.summary)
        self.table = make_table(
            [
                self.tr("Kind"),
                self.tr("Found"),
                self.tr("Passages") if self.for_documents else self.tr("Rows"),
                self.tr("What to do"),
                self.tr("Stand-in"),
            ],
            0,
        )
        header = self.table.horizontalHeader()
        for section, width in ((COLUMN_ACTION, 190), (COLUMN_STYLE, 220)):
            header.setSectionResizeMode(section, QHeaderView.ResizeMode.Fixed)
            header.resizeSection(section, width)
        found.body.addWidget(self.table)
        found.body.addWidget(label(self.tr("Examples (only shown here, never saved)"), "CardLabel"))
        self.examples = QPlainTextEdit()
        self.examples.setReadOnly(True)
        self.examples.setMaximumHeight(130)
        found.body.addWidget(self.examples)
        layout.addWidget(found)
        layout.addStretch(1)

        self.status = label("", "Secondary", word_wrap=True)
        outer.addWidget(self.status)
        buttons = QHBoxLayout()
        self.save = QPushButton(self.tr("Save profile"))
        buttons.addWidget(self.save)
        self.stop = QPushButton(self.tr("Stop masking the documents"))
        self.stop.setVisible(self.for_documents and current is not None)
        buttons.addWidget(self.stop)
        buttons.addStretch(1)
        close = QPushButton(self.tr("Close"))
        close.clicked.connect(self.reject)
        buttons.addWidget(close)
        self.write = QPushButton(
            self.tr("Mask in the documents") if self.for_documents else self.tr("Write masked copy")
        )
        self.write.setObjectName("Primary")
        buttons.addWidget(self.write)
        outer.addLayout(buttons)

        self.profile_choice.currentIndexChanged.connect(self._profile_chosen)
        self.words.textChanged.connect(self._fill_table)
        self.pattern.textChanged.connect(self._fill_table)
        self.table.currentCellChanged.connect(lambda row, *_: self._show_examples(row))
        self.scan.clicked.connect(self.start_scan)
        self.save.clicked.connect(self.save_profile)
        self.write.clicked.connect(self.write_copy)
        self.stop.clicked.connect(self.stop_masking)
        self._fill_table()
        if current is not None:
            self.show_profile(current)

    # --- the profile on screen ------------------------------------------------------------

    def kind_names(self) -> dict[str, str]:
        return {
            EMAIL: self.tr("E-mail addresses"),
            PHONE: self.tr("Phone numbers"),
            ID_NUMBER: self.tr("Turkish ID numbers (checked)"),
            IBAN: self.tr("IBANs (checked)"),
            CARD: self.tr("Card numbers (checked)"),
            IP: self.tr("IP addresses"),
            URL: self.tr("Web addresses"),
            WORDS: self.tr("Your words"),
            PATTERN: self.tr("Your pattern"),
        }

    def detectors(self) -> list[str]:
        own = []
        if self.words.toPlainText().strip():
            own.append(WORDS)
        if self.pattern.text().strip():
            own.append(PATTERN)
        return [*own, EMAIL, PHONE, ID_NUMBER, IBAN, CARD, IP, URL]

    def _lines(self, widget: QPlainTextEdit) -> list[str]:
        return [line.strip() for line in widget.toPlainText().splitlines() if line.strip()]

    def current_profile(self) -> MaskingProfile:
        self._read_choices()
        custom = []
        if WORDS in self.detectors():
            custom.append(CustomDetector(name=WORDS, words=self._lines(self.words)))
        if PATTERN in self.detectors():
            custom.append(CustomDetector(name=PATTERN, pattern=self.pattern.text().strip()))
        tags = {WORDS: self.words_tag.text().strip(), PATTERN: self.pattern_tag.text().strip()}
        rules = []
        for detector in self.detectors():
            action, style = self.choices.get(detector, ("keep", "tag"))
            rules.append(
                Rule(detector=detector, action=action, style=style, tag=tags.get(detector) or None)
            )
        checked = [
            self.columns.item(i).text()
            for i in range(self.columns.count())
            if self.columns.item(i).checkState() == Qt.CheckState.Checked
        ]
        all_columns = len(checked) == self.columns.count()
        return MaskingProfile(
            name=self.profile_name.text().strip() or self.tr("Profile"),
            rules=rules,
            custom=custom,
            columns=None if all_columns else checked,
            allow=self._lines(self.allow),
        )

    def show_profile(self, profile: MaskingProfile) -> None:
        self.profile_name.setText(profile.name)
        own = {c.name: c for c in profile.custom}
        self.words.setPlainText("\n".join(own[WORDS].words) if WORDS in own else "")
        self.pattern.setText(own[PATTERN].pattern or "" if PATTERN in own else "")
        self.words_tag.setText(profile.tag(WORDS) if WORDS in own else "NAME")
        self.pattern_tag.setText(profile.tag(PATTERN) if PATTERN in own else "CODE")
        self.allow.setPlainText("\n".join(profile.allow))
        for i in range(self.columns.count()):
            item = self.columns.item(i)
            chosen = profile.columns is None or item.text() in profile.columns
            item.setCheckState(Qt.CheckState.Checked if chosen else Qt.CheckState.Unchecked)
        self.choices = {rule.detector: (rule.action, rule.style) for rule in profile.rules}
        self._fill_table(read=False)

    def _profile_chosen(self) -> None:
        wanted = self.profile_choice.currentData()
        profile = next((p for p in self.profiles if p.name == wanted), None)
        self.show_profile(profile or MaskingProfile(name=""))

    def _read_choices(self) -> None:
        for row in range(self.table.rowCount()):
            kind = self.table.item(row, COLUMN_KIND)
            action = self.table.cellWidget(row, COLUMN_ACTION)
            style = self.table.cellWidget(row, COLUMN_STYLE)
            if kind and isinstance(action, QComboBox) and isinstance(style, QComboBox):
                self.choices[kind.data(Qt.ItemDataRole.UserRole)] = (
                    action.currentData(),
                    style.currentData(),
                )

    def _fill_table(self, read: bool = True) -> None:
        if read:
            self._read_choices()
        names = self.kind_names()
        detectors = self.detectors()
        self.table.setRowCount(len(detectors))
        for row, detector in enumerate(detectors):
            kind = QTableWidgetItem(names[detector])
            kind.setData(Qt.ItemDataRole.UserRole, detector)
            kind.setFlags(kind.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.table.setItem(row, COLUMN_KIND, kind)
            action, style = self.choices.get(detector, ("keep", "tag"))
            self.table.setCellWidget(row, COLUMN_ACTION, self._action_box(action))
            self.table.setCellWidget(row, COLUMN_STYLE, self._style_box(detector, style))
            self._sync_style(row)
            action_box = self.table.cellWidget(row, COLUMN_ACTION)
            if isinstance(action_box, QComboBox):
                action_box.currentIndexChanged.connect(lambda _i, r=row: self._sync_style(r))
        self._show_counts()
        fit_height(self.table)

    def _action_box(self, action: Action) -> QComboBox:
        box = QComboBox()
        names = {
            "keep": self.tr("Keep"),
            "mask": self.tr("Mask"),
            "remove_row": self.tr("Leave out the passages")
            if self.for_documents
            else self.tr("Leave out the rows"),
        }
        for value in ACTIONS:
            box.addItem(names[value], value)
        box.setCurrentIndex(ACTIONS.index(action))
        return box

    def _style_box(self, detector: str, style: Style) -> QComboBox:
        tag = DEFAULT_TAGS.get(detector, self._own_tag(detector))
        box = QComboBox()
        names = {
            "tag": f"[{tag}]",
            "pseudonym": self.tr("Numbered: %1").replace("%1", f"[{tag}_1]"),
            "partial": self.tr("Partly hidden"),
        }
        for value in STYLES:
            box.addItem(names[value], value)
        box.setCurrentIndex(STYLES.index(style))
        return box

    def _own_tag(self, detector: str) -> str:
        edit = self.words_tag if detector == WORDS else self.pattern_tag
        return edit.text().strip() or detector.upper()

    def _sync_style(self, row: int) -> None:
        action = self.table.cellWidget(row, COLUMN_ACTION)
        style = self.table.cellWidget(row, COLUMN_STYLE)
        if isinstance(action, QComboBox) and isinstance(style, QComboBox):
            style.setEnabled(action.currentData() == "mask")

    def _show_counts(self) -> None:
        report = self.report
        for row in range(self.table.rowCount()):
            kind = self.table.item(row, COLUMN_KIND)
            scan = report.get(kind.data(Qt.ItemDataRole.UserRole)) if report and kind else None
            found = text.integer(scan.found) if scan else "-"
            rows = text.integer(scan.rows) if scan else "-"
            for column, value in ((COLUMN_FOUND, found), (COLUMN_ROWS, rows)):
                item = QTableWidgetItem(value)
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.table.setItem(row, column, item)

    def _show_examples(self, row: int) -> None:
        kind = self.table.item(row, COLUMN_KIND) if row >= 0 else None
        if self.report is None or kind is None:
            self.examples.clear()
            return
        scan = self.report.get(kind.data(Qt.ItemDataRole.UserRole))
        lines = [self._example_line(example) for example in scan.examples]
        if scan.allowed:
            lines.append(
                self.tr("%1 found values are on the never-mask list.").replace(
                    "%1", text.integer(scan.allowed)
                )
            )
        self.examples.setPlainText("\n".join(lines) or self.tr("Nothing found."))

    def _example_line(self, example: Example) -> str:
        """One finding in its context; for documents, where names the document and page."""
        if self.for_documents:
            where = example.field
        else:
            where = (
                self.tr("Row %1, %2")
                .replace("%1", text.integer(example.row + 1))
                .replace("%2", example.field)
            )
        return f"{where}: …{example.before} [{example.value}] {example.after}…"

    # --- actions --------------------------------------------------------------------------

    def show_status(self, message: str, error: bool = False) -> None:
        color = COLORS["danger"] if error else COLORS["text_secondary"]
        self.status.setStyleSheet(f"color: {color};")
        self.status.setText(message)

    def _checked_profile(self) -> MaskingProfile | None:
        try:
            profile = self.current_profile()
            check_profile(profile)
        except Exception as exc:  # a TunehiveError or a pydantic error: both shown plainly
            self.show_status(text.exception_message(exc), error=True)
            return None
        return profile

    def start_scan(self) -> None:
        profile = self._checked_profile()
        if profile is None:
            return
        self.scan.setEnabled(False)
        self.show_status(self.tr("Scanning…"))

        def done(report: ScanReport) -> None:
            if isValid(self.table):
                self.scan.setEnabled(True)
                self.show_report(report)

        def failed(exc: Exception) -> None:
            if isValid(self.status):
                self.scan.setEnabled(True)
                self.show_status(text.exception_message(exc), error=True)

        run_in_background(lambda: self.scan_fn(profile), done, failed)

    def show_report(self, report: ScanReport) -> None:
        self.report = report
        total = sum(scan.found for scan in report.detectors)
        kinds = sum(1 for scan in report.detectors if scan.found)
        if self.for_documents:
            found = self.tr(
                "%1 passages scanned: %2 values of %3 kinds found. Choose what to do with each."
            )
            nothing = self.tr("%1 passages scanned: nothing found.")
        else:
            found = self.tr(
                "%1 rows scanned: %2 values of %3 kinds found. Choose what to do with each."
            )
            nothing = self.tr("%1 rows scanned: nothing found.")
        self.summary.setText(
            (found if total else nothing)
            .replace("%1", text.integer(report.rows))
            .replace("%2", text.integer(total))
            .replace("%3", text.integer(kinds))
        )
        self.show_status("")
        self._show_counts()
        first = next((i for i, s in enumerate(report.detectors) if s.found), 0)
        self.table.setCurrentCell(min(first, self.table.rowCount() - 1), COLUMN_KIND)
        self._show_examples(self.table.currentRow())

    def save_profile(self) -> None:
        profile = self._checked_profile()
        if profile is None:
            return
        try:
            self.save_fn(profile)
        except Exception as exc:
            self.show_status(text.exception_message(exc), error=True)
            return
        self.profiles = [p for p in self.profiles if p.name != profile.name] + [profile]
        if self.profile_choice.findData(profile.name) < 0:
            self.profile_choice.addItem(profile.name, profile.name)
        self.profile_choice.blockSignals(True)
        self.profile_choice.setCurrentIndex(self.profile_choice.findData(profile.name))
        self.profile_choice.blockSignals(False)
        self.show_status(self.tr("Saved the profile “%1”.").replace("%1", profile.name))

    def write_copy(self) -> None:
        profile = self._checked_profile()
        if profile is None:
            return
        if all(rule.action == "keep" for rule in profile.rules):
            self.show_status(
                self.tr("Everything is set to Keep: choose what to mask or leave out first."),
                error=True,
            )
            return
        if self.for_documents:
            self._set_documents_masking(profile)
            return
        apply_fn, output_folder = self.apply_fn, self.output_folder
        if apply_fn is None or output_folder is None:
            return
        self.write.setEnabled(False)
        self.show_status(self.tr("Writing the masked copy…"))

        def done(record: MaskingRecord) -> None:
            if not isValid(self.status):
                return
            self.write.setEnabled(True)
            self.show_status(
                self.tr(
                    "Wrote %1 to the data folder: %2 values masked, %3 of %4 rows left out. "
                    "It is chosen as the dataset; the source file is unchanged."
                )
                .replace("%1", record.output_file)
                .replace("%2", text.integer(sum(record.masked.values())))
                .replace("%3", text.integer(record.removed_rows))
                .replace("%4", text.integer(record.rows_in))
            )
            self.masked.emit(output_folder / record.output_file)

        def failed(exc: Exception) -> None:
            if isValid(self.status):
                self.write.setEnabled(True)
                self.show_status(text.exception_message(exc), error=True)

        run_in_background(lambda: apply_fn(profile), done, failed)

    def stop_masking(self) -> None:
        self._set_documents_masking(None)

    def _set_documents_masking(self, profile: MaskingProfile | None) -> None:
        if self.documents_fn is None:
            return
        try:
            self.documents_fn(profile)
        except Exception as exc:
            self.show_status(text.exception_message(exc), error=True)
            return
        self.stop.setVisible(profile is not None)
        self.show_status(
            self.tr(
                "The passages will be masked with “%1” from the next indexing on. "
                "Index the documents again to use it."
            ).replace("%1", profile.name)
            if profile is not None
            else self.tr("The passages will no longer be masked. Index the documents again.")
        )
        self.documents_masking_changed.emit()
