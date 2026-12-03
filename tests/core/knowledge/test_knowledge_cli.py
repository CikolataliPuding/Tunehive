"""The knowledge commands, with a stand-in embedding model (no download)."""

import hashlib
import re
from collections.abc import Sequence
from pathlib import Path

import pytest

from tunehive.cli import main
from tunehive.core.evaluation import embeddings


class WordEmbedder:
    def __init__(self, *_args: object, **_kwargs: object) -> None:
        self.model_id = "test/words"
        self.revision = "r1"

    def __call__(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            vector = [0.0] * 32
            for word in re.findall(r"\w+", text.casefold()):
                vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % 32] += 1.0
            vectors.append(vector)
        return vectors


def test_add_index_search_and_remove(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(embeddings, "TransformerEmbedder", WordEmbedder)
    project = tmp_path / "proj"
    assert main(["init", str(project)]) == 0
    assert main(["assistant", "create", "Bakım", "--project", str(project)]) == 0
    manual = tmp_path / "kilavuz.txt"
    manual.write_text(
        "Yağ filtresi 2000 saatte değiştirilir.\n\nEmniyet valfi ayda bir test edilir.",
        encoding="utf-8",
    )
    unsupported = tmp_path / "tablo.xlsx"
    unsupported.write_bytes(b"x")
    capsys.readouterr()

    code = main(
        ["knowledge", "add", "bakim", str(manual), str(unsupported), "--project", str(project)]
    )
    out, err = capsys.readouterr()
    assert code == 1  # one file could not be added; the other was
    assert "Added kilavuz.txt" in out
    assert "tablo.xlsx" in err and "PDF, Word" in err

    assert main(["knowledge", "list", "bakim", "--project", str(project)]) == 0
    assert "Not indexed yet." in capsys.readouterr().out

    assert main(["knowledge", "index", "bakim", "--project", str(project)]) == 0
    out = capsys.readouterr().out
    assert "Indexed 1 documents" in out and "Knowledge version: sha256:" in out
    assert main(["events", "--project", str(project)]) == 0
    assert "Knowledge indexed: 1 documents" in capsys.readouterr().out

    assert main(["knowledge", "search", "bakim", "emniyet valfi", "--project", str(project)]) == 0
    out = capsys.readouterr().out
    assert out.startswith("1. kilavuz.txt, page 1")
    assert "Emniyet valfi" in out

    assert main(["knowledge", "remove", "bakim", "kilavuz.txt", "--project", str(project)]) == 0
    assert main(["knowledge", "list", "bakim", "--project", str(project)]) == 0
    assert "No documents" in capsys.readouterr().out
