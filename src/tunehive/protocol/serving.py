"""Schemas for serving published assistants: the OpenAI-compatible API, feedback, and
the Hub's private link to its serving process.

The public API follows the OpenAI chat completions format closely enough for common
clients (``base_url = http://hub:8765/v1``, the API key is the user's Hub token, the
model is the assistant ID). Fields beyond the supported ones are ignored, not acted
on; sizes are capped.
"""

from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from tunehive.protocol.events import Id

MAX_MESSAGES = 50
MAX_MESSAGE_CHARS = 20_000
MAX_NEW_TOKENS = 2048
SERVING_SECRET_HEADER = "X-Tunehive-Serving"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class _Lenient(BaseModel):
    """OpenAI clients send fields we don't use (``top_p``, ``user``...): ignored."""

    model_config = ConfigDict(extra="ignore", frozen=True, allow_inf_nan=False)


class ChatMessage(_Lenient):
    role: Literal["system", "user", "assistant"]
    content: Annotated[str, Field(max_length=MAX_MESSAGE_CHARS)]


class ChatRequest(_Lenient):
    model: Id
    """The assistant ID; its published version answers."""
    messages: Annotated[list[ChatMessage], Field(min_length=1, max_length=MAX_MESSAGES)]
    max_tokens: Annotated[int, Field(ge=1, le=MAX_NEW_TOKENS)] | None = None
    max_completion_tokens: Annotated[int, Field(ge=1, le=MAX_NEW_TOKENS)] | None = None
    temperature: Annotated[float, Field(ge=0, le=2)] | None = None
    stream: bool = False


class ChoiceMessage(_Strict):
    role: Literal["assistant"] = "assistant"
    content: str


class Choice(_Strict):
    index: int = 0
    message: ChoiceMessage
    finish_reason: Literal["stop", "length"]


class Usage(_Strict):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class AnswerSource(_Strict):
    """A passage an answer was given with: its number in the prompt, document, page."""

    number: int
    document: Annotated[str, Field(max_length=300)]
    page: int
    score: float
    lines: tuple[int, int] | None = None
    """For logs: the passage's first and last line in the file (then ``page`` is 1)."""


class TunehiveInfo(_Strict):
    assistant_id: Id
    version_id: Id
    sources: list[AnswerSource] = []
    """The passages of the assistant's documents the answer was given with."""


class ChatResponse(_Strict):
    id: str
    """Pass it to the feedback endpoint to rate this answer."""
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: Id
    choices: list[Choice]
    usage: Usage
    tunehive: TunehiveInfo


class ModelCard(_Strict):
    id: Id
    object: Literal["model"] = "model"
    created: int
    owned_by: str = "tunehive"
    name: str
    """The assistant's name, for a model picker."""
    version_id: Id


class ModelList(_Strict):
    object: Literal["list"] = "list"
    data: list[ModelCard]


# --- feedback ----------------------------------------------------------------------------


class Feedback(_Strict):
    completion_id: Annotated[str, Field(min_length=1, max_length=64)]
    rating: Literal["up", "down"]
    comment: Annotated[str, Field(max_length=2000)] | None = None


class FeedbackItem(_Strict):
    """A rated answer, for the people who build the assistant (its next dataset)."""

    completion_id: str
    assistant_id: Id
    version_id: Id
    user_id: Id
    rating: Literal["up", "down"]
    comment: str | None
    question: str
    answer: str
    created_at: AwareDatetime


class FeedbackList(_Strict):
    items: list[FeedbackItem]


# --- the Hub and its serving process (localhost only) -------------------------------------


class GenerateRequest(_Strict):
    messages: list[ChatMessage]
    max_new_tokens: Annotated[int, Field(ge=1, le=MAX_NEW_TOKENS)]
    temperature: Annotated[float, Field(ge=0, le=2)] = 0.0


class GenerateResult(_Strict):
    text: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: Literal["stop", "length"]
    sources: list[AnswerSource] = []
