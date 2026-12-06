"""Advice on the data: the training dataset, generated questions and the eval set."""

from tunehive.core.advice.types import Advice
from tunehive.core.synthetic.run import GenerationRecord

DUPLICATE_SHARE = 0.2
"""Share of duplicate rows from which the dataset itself is probably at fault."""
WEAK_GENERATOR_SHARE = 0.5
"""Share of a generation's output the quality checks kept out (or could not read)
from which a larger model is likely to do better."""
WEAK_GENERATOR_MIN = 10
"""Fewer pairs than this are too few to judge the model by."""
NOT_QUALITY = frozenset({"duplicate", "same_as_eval"})
"""Rejections that say nothing about the model's writing."""
SMALL_EVAL_SET = 30
"""Below this many questions, each one moves the score by more than 3 points."""


def duplicates_advice(num_rows: int, dropped_duplicates: int) -> list[Advice]:
    """Many rows are exact or normalized duplicates of others.

    Duplicates are dropped before the split anyway (after Unicode NFKC, casefolding and
    collapsing whitespace). From ``DUPLICATE_SHARE`` (20%) of the rows on, the file is
    probably a bad export or merge, and the dataset is smaller than it looks.
    """
    if num_rows <= 0 or dropped_duplicates / num_rows < DUPLICATE_SHARE:
        return []
    return [
        Advice(
            key="advice.many_duplicates",
            params={
                "count": dropped_duplicates,
                "total": num_rows,
                "percent": round(100 * dropped_duplicates / num_rows),
                "left": num_rows - dropped_duplicates,
            },
        )
    ]


def question_generation_advice(record: GenerationRecord) -> list[Advice]:
    """Most of a generation's pairs were kept out by the checks: try a larger model.

    Counts the pairs the quality checks kept out (answer not in the passage, question
    that needs the passage, too short or long, about the sources) plus replies with no
    usable pair. Duplicates and pairs that repeat an eval question are not the model's
    fault and are left out. From ``WEAK_GENERATOR_SHARE`` (half) of at least
    ``WEAK_GENERATOR_MIN`` (10) attempts on, a larger model is likely to do better.
    """
    failed = record.unreadable_replies + sum(
        count for reason, count in record.rejected.items() if reason not in NOT_QUALITY
    )
    attempts = record.generated + record.unreadable_replies
    if attempts < WEAK_GENERATOR_MIN or failed / attempts < WEAK_GENERATOR_SHARE:
        return []
    return [
        Advice(
            key="advice.weak_question_model",
            params={"percent": round(100 * failed / attempts), "model": record.model.model_id},
        )
    ]


def eval_set_advice(questions: int) -> list[Advice]:
    """An eval set too small for its scores to tell close results apart.

    With fewer than ``SMALL_EVAL_SET`` (30) questions, one question moves the score by
    more than 3 points, so a difference of a few points between two runs may be chance.
    The overlap with the training data is reported by the evaluation itself
    (``EvalReport.training_overlap``), so it is not repeated here.
    """
    if not 0 < questions < SMALL_EVAL_SET:
        return []
    return [
        Advice(
            key="advice.small_eval_set",
            severity="info",
            params={"count": questions, "points": round(100 / questions, 1)},
        )
    ]
