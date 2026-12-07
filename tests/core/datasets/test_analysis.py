"""A first look at a dataset: kind, columns, repeats, lengths, languages, labels, topics."""

import hashlib
import re
from collections.abc import Sequence

from tunehive.core.datasets.analysis import (
    analyze_rows,
    cluster_texts,
    guess_label_column,
    guess_language,
    guess_text_column,
)


def test_instruction_data_is_recognized_and_checked() -> None:
    rows = [
        {"instruction": "Basınç kaç bar?", "output": "10 bar."},
        {"instruction": "basınç KAÇ bar?", "output": "10 bar."},
        {"instruction": "", "output": ""},
        {"instruction": "What is the oil interval?", "output": "Every 2000 hours."},
    ]
    analysis = analyze_rows(rows)
    assert analysis.kind == "instruction"
    assert analysis.text_column is None
    assert analysis.rows == 4
    assert analysis.duplicates == 1
    assert analysis.empty == 1
    assert analysis.languages == {"tr": 2, "en": 1}
    assert analysis.labels is None
    columns = {c.name: c for c in analysis.columns}
    assert columns["instruction"].filled == 3
    assert columns["instruction"].kind == "text"


def test_mixed_labeled_and_unlabeled_text() -> None:
    rows: list[dict[str, object]] = [
        {"metin": "Kargo gecikti, hâlâ gelmedi.", "etiket": "şikayet"},
        {"metin": "Ürün harika, teşekkürler.", "etiket": "övgü"},
        {"metin": "Siparişim nerede?", "etiket": "şikayet"},
        {"metin": "İade nasıl yapılır?", "etiket": ""},
        {"metin": "Çok memnun kaldım.", "etiket": None},
    ]
    assert guess_label_column(rows) == "etiket"
    assert guess_text_column(rows) == "metin"
    analysis = analyze_rows(rows)
    assert analysis.kind == "labeled"
    assert analysis.text_column == "metin"
    labels = analysis.labels
    assert labels is not None
    assert (labels.labeled, labels.unlabeled, labels.distinct) == (3, 2, 2)
    assert labels.counts == {"şikayet": 2, "övgü": 1}
    assert labels.imbalance == 2.0


def test_unknown_data_uses_the_longest_text_column() -> None:
    rows = [{"id": 1, "body_text": "a long description here"}, {"id": 2, "body_text": "more"}]
    analysis = analyze_rows(rows)
    assert analysis.kind == "unknown"
    assert analysis.text_column == "body_text"
    assert {c.name: c.kind for c in analysis.columns} == {"id": "number", "body_text": "text"}
    lengths = analysis.lengths
    assert lengths is not None
    assert (lengths.shortest, lengths.longest) == (4, 23)


def test_language_is_a_rough_guess() -> None:
    assert guess_language("Bu bir deneme ve çok kısa.") == "tr"
    assert guess_language("This is a test of the parser.") == "en"
    assert guess_language("12345 !!!") == "other"


def words_embed(texts: Sequence[str]) -> list[list[float]]:
    vectors = []
    for text in texts:
        vector = [0.0] * 32
        for word in re.findall(r"\w+", text.casefold()):
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % 32] += 1.0
        vectors.append(vector)
    return vectors


def test_texts_group_by_topic() -> None:
    shipping = [f"kargo teslimat gecikti paket {i}" for i in range(6)]
    payment = [f"ödeme kart fatura iade ücret {i}" for i in range(6)]
    clusters = cluster_texts([*shipping, *payment, ""], words_embed, groups=2)
    assert sorted(c.size for c in clusters) == [6, 6]
    topics = [set(c.terms) for c in clusters]
    assert any({"kargo", "teslimat"} <= t for t in topics)
    assert any({"ödeme", "fatura"} <= t for t in topics)
    assert all(len(c.examples) == 3 for c in clusters)
    assert cluster_texts(["tek"], words_embed) == []
