"""Task templates: see :mod:`.model`. The templates themselves are JSON files in
``builtin/``, one per template version, named ``<template_id>-v<version>.json``."""

from functools import cache
from importlib import resources

from tunehive.core.errors import TunehiveError
from tunehive.core.templates.model import (
    AnswerStyle,
    EvalAdvice,
    ModelAdvice,
    QuestionAdvice,
    TaskTemplate,
    TemplateRef,
    answer_instruction,
)

__all__ = [
    "DEFAULT_ORDER",
    "AnswerStyle",
    "EvalAdvice",
    "ModelAdvice",
    "QuestionAdvice",
    "TaskTemplate",
    "TemplateRef",
    "all_templates",
    "answer_instruction",
    "get_template",
    "latest_template",
    "list_templates",
    "resolve",
]

DEFAULT_ORDER = ("general-qa", "maintenance-manual", "soc-assistant", "course-assistant")
"""How Studio and the CLI list the templates; others follow by ID."""


@cache
def all_templates() -> tuple[TaskTemplate, ...]:
    """Every version of every built-in template."""
    folder = resources.files(__package__) / "builtin"
    templates: list[TaskTemplate] = []
    for entry in folder.iterdir():
        if not entry.name.endswith(".json"):
            continue
        template = TaskTemplate.model_validate_json(entry.read_text(encoding="utf-8"))
        expected = f"{template.template_id}-v{template.version}.json"
        if entry.name != expected:
            raise ValueError(f"template file {entry.name} should be named {expected}")
        templates.append(template)
    return tuple(sorted(templates, key=lambda t: (t.template_id, t.version)))


def list_templates() -> list[TaskTemplate]:
    """The newest version of each template, in :data:`DEFAULT_ORDER`."""
    latest: dict[str, TaskTemplate] = {}
    for template in all_templates():
        latest[template.template_id] = template  # sorted by version: the last one wins
    order = {template_id: n for n, template_id in enumerate(DEFAULT_ORDER)}
    return sorted(latest.values(), key=lambda t: (order.get(t.template_id, len(order)), t.title))


def latest_template(template_id: str) -> TaskTemplate:
    for template in list_templates():
        if template.template_id == template_id:
            return template
    raise TunehiveError("template.unknown", template_id=template_id)


def get_template(ref: TemplateRef) -> TaskTemplate:
    """Exactly the version an assistant or a version record names."""
    for template in all_templates():
        if template.ref == ref:
            return template
    raise TunehiveError("template.not_found", template_id=ref.template_id, version=ref.version)


def resolve(ref: TemplateRef | None) -> TaskTemplate | None:
    """The template of an assistant, or None for an assistant made without one."""
    return None if ref is None else get_template(ref)
