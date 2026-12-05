"""Task templates: ready starting points for common assistants.

A template is data, not code: a JSON file per template version in ``builtin/``. It is
chosen when an assistant is created and recorded in its ``assistant.json`` as a
:class:`TemplateRef` (ID and version), so the assistant keeps the template it was made
with even after a newer version is added. Old versions are never edited or removed;
a change is a new file with the next version number.

What a template sets, and where it takes effect:

* ``answer``: how answers from the documents are written. Turned into the instruction
  in front of the passages (:func:`answer_instruction`) and stored with the search
  index, which every version copies: a version answers the way it was evaluated.
* ``not_found_answer``: what the assistant says when the documents don't cover a
  question; also stored with the index.
* ``models``: base model sizes that fit the task, and the Fast / Balanced / Best preset
  Studio starts with. Advice only: the run records the settings it really used.
* ``evaluation``: the check types for evaluation questions written from the documents.
* ``questions``: the question-writing prompt (by ID) and what to ask about. Recorded in
  the question generation's settings.
* ``guide`` and ``example_questions``: shown in Studio.

Texts people read (title, summary, guide, examples, the not-found answer) are English
and translated in Studio; texts the model reads (answer rules, question focus) stay as
written, like Tunehive's other prompts.
"""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from tunehive.core.training.presets import Preset

TEMPLATE_ID_PATTERN = r"^[a-z0-9][a-z0-9-]{0,63}$"

TextCheck = Literal["rouge_l", "semantic"]
NumberCheck = Literal["regex", "rouge_l"]


class TemplateRef(BaseModel):
    """Which template, in which version: what an assistant and its versions record."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    template_id: str = Field(pattern=TEMPLATE_ID_PATTERN)
    version: int = Field(ge=1)

    def __str__(self) -> str:
        return f"{self.template_id}@{self.version}"


class AnswerStyle(BaseModel):
    """How the assistant answers from its documents."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    say_unknown: bool = True
    """Say "I don't know" when the passages don't contain the answer."""
    cite_sources: bool = True
    """Name the passages used, like [1]."""
    concise: bool = False
    rules: tuple[str, ...] = Field(default=(), max_length=10)
    """Further instructions for the model, in English, one sentence each."""


class ModelAdvice(BaseModel):
    """Base models that suit the task, and the preset to start with."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    min_params_b: float = Field(gt=0)
    """Smallest suggested size, in billions of parameters."""
    max_params_b: float = Field(gt=0)
    preset: Preset = "balanced"

    @model_validator(mode="after")
    def _check_range(self) -> Self:
        if self.max_params_b < self.min_params_b:
            raise ValueError("max_params_b must not be below min_params_b")
        return self

    def fits(self, params_b: float) -> bool:
        """Whether a model of this size is in the range; sizes are rounded in model
        names (Qwen2.5-0.5B has 0.49 billion parameters), so 10% either way counts."""
        return self.min_params_b * 0.9 <= params_b <= self.max_params_b * 1.1


class EvalAdvice(BaseModel):
    """Check types for evaluation questions written from the documents."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    text_check: TextCheck = "rouge_l"
    """For answers without numbers: ``rouge_l`` (close wording) or ``semantic`` (close
    meaning, with the local embedding model)."""
    number_check: NumberCheck = "regex"
    """For answers with numbers: ``regex`` (every number must appear) or ``rouge_l``."""


class QuestionAdvice(BaseModel):
    """How question and answer pairs are written from the documents."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    prompt_id: str = "qa-v2"
    """The question-writing prompt (``tunehive.core.synthetic.questions.PROMPTS``).
    Templates keep the default unless they need a different one."""
    focus: tuple[str, ...] = Field(default=(), max_length=5)
    """What to ask about, in English, added to the prompt's rules."""


class TaskTemplate(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    format_version: Literal[1] = 1
    template_id: str = Field(pattern=TEMPLATE_ID_PATTERN)
    version: int = Field(ge=1)
    title: str = Field(min_length=1, max_length=100)
    summary: str = Field(min_length=1, max_length=300)
    guide: str = Field(min_length=1, max_length=2000)
    not_found_answer: str = Field(min_length=1, max_length=500)
    answer: AnswerStyle = Field(default_factory=AnswerStyle)
    models: ModelAdvice
    evaluation: EvalAdvice = Field(default_factory=EvalAdvice)
    questions: QuestionAdvice = Field(default_factory=QuestionAdvice)
    example_questions: tuple[str, ...] = Field(default=(), max_length=10)

    @property
    def ref(self) -> TemplateRef:
        return TemplateRef(template_id=self.template_id, version=self.version)

    def user_texts(self) -> list[str]:
        """Every text people read, for translation."""
        return [
            self.title,
            self.summary,
            self.guide,
            self.not_found_answer,
            *self.example_questions,
        ]


def answer_instruction(style: AnswerStyle) -> str:
    """The instruction in front of the passages. The default style gives Tunehive's
    default instruction (``tunehive.core.knowledge.retrieval.INSTRUCTION``)."""
    parts = ["Answer using only the numbered passages below."]
    if style.say_unknown:
        parts.append("If they don't contain the answer, say that you don't know.")
    if style.cite_sources:
        parts.append("Mention the passage numbers you used, like [1].")
    if style.concise:
        parts.append("Keep the answer short and to the point.")
    parts.extend(style.rules)
    return " ".join(parts)
