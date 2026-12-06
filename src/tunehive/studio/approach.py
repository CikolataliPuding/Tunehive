"""The overview's advice card: documents only, fine-tuning, or both, and what to do next.

The rules live in ``tunehive.core.advice.approach``; this card only shows their result.
"""

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QPushButton, QWidget

from tunehive.core.advice.approach import Goal, Recommendation
from tunehive.studio import text
from tunehive.studio.widgets import Card, label

GOALS: tuple[Goal, ...] = ("unknown", "facts", "style")


class ApproachCard(Card):
    """Which approach fits the assistant, why, and a button to the next step."""

    step_requested = Signal(str, str)
    """``(tab, message key of the next step)``."""
    goal_changed = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.recommendation: Recommendation | None = None
        header = QHBoxLayout()
        header.setSpacing(8)
        header.addWidget(label(self.tr("Recommended approach"), "CardTitle"))
        header.addStretch(1)
        header.addWidget(label(self.tr("The answers need:"), "Secondary"))
        self.goal = QComboBox()
        self.goal.addItem(self.tr("Not sure yet"), "unknown")
        self.goal.addItem(self.tr("Exact facts from the documents"), "facts")
        self.goal.addItem(self.tr("A style, format or behavior"), "style")
        self.goal.setToolTip(self.tr("Tunehive weighs the approaches by what matters to you"))
        self.goal.currentIndexChanged.connect(
            lambda index: self.goal_changed.emit(str(self.goal.itemData(index)))
        )
        header.addWidget(self.goal)
        self.body.addLayout(header)
        self.headline = label("", "CardValue", word_wrap=True)
        self.body.addWidget(self.headline)
        self.reasons = label("", "Secondary", word_wrap=True)
        self.body.addWidget(self.reasons)
        footer = QHBoxLayout()
        footer.setSpacing(8)
        self.next_step: QLabel = label("", word_wrap=True)
        footer.addWidget(self.next_step, 1)
        self.open = QPushButton()
        self.open.setObjectName("Primary")
        self.open.clicked.connect(self._open)
        footer.addWidget(self.open)
        self.body.addLayout(footer)

    def set_goal(self, goal: str) -> None:
        """Show a saved goal without emitting ``goal_changed``."""
        index = self.goal.findData(goal if goal in GOALS else "unknown")
        self.goal.blockSignals(True)
        self.goal.setCurrentIndex(max(index, 0))
        self.goal.blockSignals(False)

    def set_recommendation(self, recommendation: Recommendation) -> None:
        self.recommendation = recommendation
        headlines = {
            "add_data": self.tr("Add documents or training data first"),
            "documents": self.tr("Documents only: the base model answers from the documents"),
            "fine_tune": self.tr("Fine-tune the model"),
            "both": self.tr("Both: fine-tune and answer from the documents"),
        }
        self.headline.setText(headlines[recommendation.approach])
        lines = [
            "• " + text.error_message(reason.key, reason.params)
            for reason in recommendation.reasons
        ]
        self.reasons.setText("\n".join(lines))
        self.reasons.setVisible(bool(lines))
        self.next_step.setText(
            self.tr("Next: %1").replace("%1", text.error_message(recommendation.next_key))
        )
        buttons = {
            "knowledge": self.tr("Open Documents"),
            "questions": self.tr("Open Questions"),
            "dataset": self.tr("Open Dataset"),
            "model": self.tr("Choose a base model"),
            "evaluation": self.tr("Open Evaluation"),
            "publish": self.tr("Open Publish"),
        }
        self.open.setText(buttons[recommendation.next_step])

    def _open(self) -> None:
        if self.recommendation is not None:
            self.step_requested.emit(self.recommendation.next_step, self.recommendation.next_key)
