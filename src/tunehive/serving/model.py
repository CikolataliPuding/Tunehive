"""A version loaded for answering: its base model with its adapter.

A documents-only version has no adapter: its base model answers alone, with the
passages of its documents as context, in full precision as it was evaluated.
Built on the same loading code as training and evaluation, so a version answers the
way it was evaluated. The prompt is formatted like the training data: the chat
template for chat-format versions, the instruction template (with the last user
message as the instruction) for instruction-format versions.
"""

from pathlib import Path
from threading import Lock
from typing import Any, Literal

from tunehive.core.assistants.versions import KNOWLEDGE_COPY, VERSION_FILE, VersionRecord
from tunehive.core.datasets.formatting import instruction_prompt
from tunehive.core.errors import TunehiveError
from tunehive.core.evaluation.generation import context_length, generation_budget
from tunehive.core.knowledge.base import INDEX_FILE
from tunehive.core.knowledge.retrieval import Retriever, Source
from tunehive.core.models.hardware import detect_hardware
from tunehive.core.models.sources import ResolvedModel, model_on_server, resolve_model
from tunehive.core.training.types import ADAPTER_DIR
from tunehive.protocol.serving import AnswerSource, ChatMessage, GenerateRequest, GenerateResult


def render_chat(
    tokenizer: Any, messages: list[ChatMessage], dataset_format: str, context: str = ""
) -> str:
    """The prompt for a conversation, formatted like the version's training data.

    ``context`` (passages of the assistant's documents) goes where evaluation put it:
    the instruction format's input, or before the question in the last user message.
    """
    if dataset_format == "chat":
        turns = [{"role": m.role, "content": m.content} for m in messages]
        if context:
            last = max(i for i, turn in enumerate(turns) if turn["role"] == "user")
            turns[last] = {"role": "user", "content": f"{context}\n\n{turns[last]['content']}"}
        text: str = tokenizer.apply_chat_template(turns, tokenize=False, add_generation_prompt=True)
        return text
    question = next((m.content for m in reversed(messages) if m.role == "user"), "")
    return instruction_prompt({"instruction": question, "input": context})


class ServedModel:
    def __init__(
        self,
        version_dir: Path,
        models_dir: Path | None = None,
        device_preference: Literal["auto", "cuda", "mps", "cpu"] = "auto",
    ) -> None:
        """``version_dir`` holds ``version.json``, the ``adapter`` folder (trained
        versions) and the ``knowledge`` folder (versions with documents)."""
        from tunehive.core.training.runner import choose_device, load_base_model

        self.version = VersionRecord.model_validate_json(
            (version_dir / VERSION_FILE).read_text(encoding="utf-8")
        )
        base = self.version.base_model
        ref = model_on_server(base.model_id, base.revision, models_dir)
        self.resolved: ResolvedModel = resolve_model(ref)
        knowledge = version_dir / KNOWLEDGE_COPY
        self.retriever: Retriever | None = (
            Retriever.open(knowledge) if (knowledge / INDEX_FILE).is_file() else None
        )
        documents_only = self.version.kind == "documents"
        if documents_only and self.retriever is None:
            raise TunehiveError("knowledge.no_index")
        method: Literal["lora", "qlora"] = "qlora" if self.version.method == "qlora" else "lora"
        hardware = detect_hardware()
        if method == "qlora" and hardware.device != "cuda":
            method = "lora"  # 4-bit loading needs CUDA; the adapter works on full weights too
        self.device = choose_device(device_preference, method, hardware)
        model, tokenizer = load_base_model(self.resolved, method, self.device, hardware)
        tokenizer.padding_side = "left"
        tokenizer.truncation_side = "left"
        if documents_only:
            self.model: Any = model  # no adapter: the base model as it was evaluated
        else:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(model, str(version_dir / ADAPTER_DIR))
        if method != "qlora":
            self.model.to(self.device)
        self.model.eval()
        self.tokenizer = tokenizer
        self.context = context_length(model.config)
        self.dataset_format = self.version.prompt_format
        self._lock = Lock()

    def generate(self, request: GenerateRequest) -> GenerateResult:
        import torch

        context: str = ""
        found: list[Source] = []
        if self.retriever is not None:
            question = next((m.content for m in reversed(request.messages) if m.role == "user"), "")
            context, found = self.retriever.context(question)
            if not found:
                # The documents don't cover it: say so instead of letting the model guess.
                return GenerateResult(
                    text=self.retriever.not_found_answer,
                    prompt_tokens=0,
                    completion_tokens=0,
                    finish_reason="stop",
                )
        prompt = render_chat(self.tokenizer, request.messages, self.dataset_format, context)
        inputs = self.tokenizer(
            [prompt],
            return_tensors="pt",
            add_special_tokens=self.dataset_format == "instruction",
            truncation=self.context is not None,
            max_length=self.context - 1 if self.context is not None else None,
        ).to(self.device)
        prompt_tokens = int(inputs["input_ids"].shape[1])
        budget = generation_budget(prompt_tokens, request.max_new_tokens, self.context)
        sampling: dict[str, Any] = (
            {"do_sample": True, "temperature": request.temperature}
            if request.temperature > 0
            else {"do_sample": False}
        )
        with self._lock, torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=budget,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
                **sampling,
            )
        new_tokens = output[0, prompt_tokens:]
        completion_tokens = int(new_tokens.shape[0])
        text = str(self.tokenizer.decode(new_tokens, skip_special_tokens=True)).strip()
        ended = completion_tokens < budget or (
            completion_tokens > 0 and int(new_tokens[-1]) == self.tokenizer.eos_token_id
        )
        return GenerateResult(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            finish_reason="stop" if ended else "length",
            sources=[AnswerSource.model_validate(s.model_dump()) for s in found],
        )
