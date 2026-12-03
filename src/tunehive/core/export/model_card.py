"""Model cards for exported versions.

Numbers and identifiers only: no dataset rows, eval questions or generated answers,
because exported models may be shared further than the project itself.
"""

from typing import Literal

from tunehive.core.assistants.project import Assistant
from tunehive.core.assistants.versions import VersionRecord


def render_model_card(
    assistant: Assistant,
    version: VersionRecord,
    export_format: Literal["adapter", "merged"],
    dtype: str | None,
) -> str:
    base = version.base_model
    dataset, method = version.dataset, version.method
    if dataset is None or method is None:
        raise ValueError("only trained versions are exported")
    front_matter = ["---"]
    if base.license:
        front_matter.append(f"license: {base.license}")
    front_matter += [
        f"base_model: {base.model_id}",
        "library_name: " + ("peft" if export_format == "adapter" else "transformers"),
        "tags:",
        "  - tunehive",
        f"  - {method}",
        "---",
    ]

    lines = [
        *front_matter,
        "",
        f"# {assistant.name} ({version.version_id})",
        "",
        "Exported from Tunehive. "
        + (
            "This is a LoRA adapter: load it on top of the base model below."
            if export_format == "adapter"
            else f"The LoRA adapter is merged into the base model ({dtype} weights)."
        ),
        "",
        "## Provenance",
        "",
        f"- Assistant: `{assistant.assistant_id}`, version `{version.version_id}`, "
        f"run `{version.run_id}`",
        f"- Base model: `{base.model_id}`"
        + (f" at revision `{base.revision}`" if base.revision else ""),
        f"- Base model license: {base.license or 'unknown, check the base model'}",
        f"- Training: {method.upper()} supervised fine-tuning",
        f"- Dataset: {dataset.name or 'not shared'}, {dataset.num_rows} rows, "
        f"{dataset.format} format, `{dataset.version_id}`",
        *(
            [
                f"- Dataset source: Hugging Face `{source.repo_id}` ({source.split})"
                + (f" at revision `{source.revision}`" if source.revision else "")
                + f", license {source.license or 'unknown'}"
            ]
            if (source := dataset.source) is not None
            else []
        ),
        f"- Adapter SHA-256: `{version.adapter_sha256}`",
        f"- Created: {version.created_at:%Y-%m-%d %H:%M} UTC",
    ]
    if version.method == "qlora" and export_format == "merged":
        lines += [
            "",
            "Note: the adapter was trained on a 4-bit quantized base model and merged into "
            "the 16-bit base. Outputs can differ slightly from the evaluated 4-bit setup.",
        ]

    lines += ["", "## Evaluation", ""]
    if version.validation_metrics:
        metrics = ", ".join(f"{k} {v:.4f}" for k, v in sorted(version.validation_metrics.items()))
        lines.append(f"- Validation: {metrics}")
    summary = version.eval_summary
    lines.append(
        f"- Eval set `{version.eval_set_name}` (`{version.eval_set_hash[:19]}...`), "
        f"compared with the {summary.compared_with}: {summary.improved} improved, "
        f"{summary.regressed} regressed, {summary.unchanged} unchanged"
    )
    lines += ["", "| Variant | Pass rate | Scores |", "|---|---|---|"]
    for variant, values in summary.variants.items():
        rate = f"{values.pass_rate:.0%}" if values.pass_rate is not None else "-"
        scores = ", ".join(f"{k} {v:.3f}" for k, v in sorted(values.mean_scores.items())) or "-"
        lines.append(f"| {variant} | {rate} | {scores} |")
    return "\n".join(lines) + "\n"
