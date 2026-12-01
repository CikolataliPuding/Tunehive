from pathlib import Path

import pytest

from tunehive.core.errors import TunehiveError, render_message
from tunehive.core.models.sources import (
    ModelRef,
    local_model_id,
    read_card_license,
    resolve_model,
)
from tunehive.core.training.config import TrainingConfig
from tunehive.protocol.events import TrainingStartedPayload


def test_local_model_id_hides_the_path(tmp_path: Path) -> None:
    folder = tmp_path / "Benim Modelim (v2)"
    assert local_model_id(folder) == "local/Benim-Modelim-v2"
    # The id must be accepted by the protocol, which rejects paths.
    TrainingStartedPayload(
        base_model_id=local_model_id(folder),
        method="lora",
        dataset_version_id="sha256:ab",
        total_steps=1,
    )


def test_resolve_local_model(tiny_model_dir: Path) -> None:
    resolved = resolve_model(ModelRef(source="local", ref=str(tiny_model_dir)))
    assert resolved.load_from == str(tiny_model_dir)
    assert resolved.license == "mit"


def test_resolve_missing_local_model(tmp_path: Path) -> None:
    with pytest.raises(TunehiveError, match="could not be found"):
        resolve_model(ModelRef(source="local", ref=str(tmp_path)))


def test_card_license(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text("---\nlanguage: tr\nlicense: 'apache-2.0'\n---\nlicense: ignored\n", "utf-8")
    assert read_card_license(readme) == "apache-2.0"
    readme.write_text("# no front matter\nlicense: mit\n", "utf-8")
    assert read_card_license(readme) is None
    assert read_card_license(tmp_path / "missing.md") is None


def test_render_message_falls_back_to_key() -> None:
    assert render_message("unknown.key") == "unknown.key"
    assert render_message("dataset.missing_column", {"column": "output"}).startswith("The '")


@pytest.mark.parametrize(
    ("rows", "batch", "accum", "epochs", "max_steps", "expected"),
    [
        (12, 4, 1, 1.0, None, 3),
        (13, 4, 1, 1.0, None, 4),
        (12, 4, 2, 2.0, None, 4),
        (12, 4, 1, 0.5, None, 2),
        (1000, 4, 1, 3.0, 7, 7),
        (1, 8, 4, 1.0, None, 1),
    ],
)
def test_total_steps(
    rows: int, batch: int, accum: int, epochs: float, max_steps: int | None, expected: int
) -> None:
    config = TrainingConfig(
        assistant_id="a",
        model=ModelRef(ref="x/y"),
        dataset_path=Path("d.jsonl"),
        output_dir=Path("out"),
        batch_size=batch,
        gradient_accumulation_steps=accum,
        num_epochs=epochs,
        max_steps=max_steps,
    )
    assert config.total_steps(rows) == expected


def test_hyperparameters_are_scalars() -> None:
    config = TrainingConfig(
        assistant_id="a", model=ModelRef(ref="x/y"), dataset_path=Path("d"), output_dir=Path("o")
    )
    values = config.hyperparameters()
    assert all(isinstance(v, bool | int | float | str) for v in values.values())
    assert values["lora_target_modules"] == "all-linear"
