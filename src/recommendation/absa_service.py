
"""
CineMind ABSA service.

Import-safe adapter around the verified clause-specific pipeline in
test_complete_absa_pipeline.py.

The verified module loads spaCy and DeBERTa at import time and prints
diagnostics. This adapter imports it lazily, silences console output,
and adds per-pair error handling, confidence handling and two
precision filters. The extraction logic itself is not modified.

Pairs rejected by a filter are still returned with a reason.
"""

import contextlib
import importlib
import io
import logging
import re
import sys
from pathlib import Path

logger = logging.getLogger("cinemind.absa")

MODULE_DIR = Path(__file__).resolve().parent
PIPELINE_MODULE = "test_complete_absa_pipeline"

# This threshold is a heuristic, not calibrated against a gold standard.
DEFAULT_CONFIDENCE_THRESHOLD = 0.80
MAX_REVIEW_CHARS = 5000

# Non-evaluative modifiers: ordinals and role/type descriptors.
NON_EVALUATIVE_MODIFIERS = {
    "first", "second", "third", "fourth", "fifth",
    "last", "next", "previous", "final", "opening", "closing",
    "lead", "leading", "main", "supporting",
    "background", "visual", "acting", "sound",
    "other", "whole", "entire",
}

# Narrow filter for hypothetical or counterfactual constructions.
HEDGE_PATTERN = re.compile(
    r"\b(?:could|should|would|might|may)\s+(?:have\s+been|be|have)\b"
    r"|\bwish(?:ed)?\b"
    r"|\bif only\b",
    re.IGNORECASE,
)

CLAUSE_BOUNDARY = re.compile(
    r"[,;:]|\b(?:but|although|though|however|while|whereas|yet)\b",
    re.IGNORECASE,
)


def load_absa_pipeline():
    """Import the verified pipeline module lazily."""

    if str(MODULE_DIR) not in sys.path:
        sys.path.insert(0, str(MODULE_DIR))

    with contextlib.redirect_stdout(io.StringIO()):
        module = importlib.import_module(PIPELINE_MODULE)

    logger.info("ABSA pipeline ready.")
    return module


def map_sentiment(label):
    """Convert classifier labels into profile sentiment labels."""

    label = str(label).strip().lower()

    if label in ("positive", "negative", "neutral"):
        return label

    if label == "label_0":
        return "negative"

    if label == "label_1":
        return "neutral"

    if label == "label_2":
        return "positive"

    raise ValueError(f"Unknown sentiment label: {label}")


def _clause_after_aspect(pair):
    """Return the text from the aspect to the end of its own clause."""

    sentence = str(pair.get("sentence") or pair.get("evidence") or "")
    aspect = " ".join(str(pair.get("aspect", "")).lower().split())

    position = sentence.lower().find(aspect) if aspect else -1

    if position < 0:
        return str(pair.get("evidence", ""))

    segment = sentence[position:]
    boundary = CLAUSE_BOUNDARY.search(segment, len(aspect))

    return segment[:boundary.start()] if boundary else segment


def rejection_reason(pair):
    """
    Return a reason if a pair should not update the profile.
    Otherwise return None.
    """

    opinion_words = str(pair.get("opinion", "")).lower().split()

    if opinion_words:
        head = opinion_words[-1].strip(".,;:!?\"'()")

        if head in NON_EVALUATIVE_MODIFIERS:
            return "non_evaluative_modifier"

    if HEDGE_PATTERN.search(_clause_after_aspect(pair)):
        return "hedged_statement"

    return None


def analyse_review(
    review,
    confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD,
    pipeline_module=None,
):
    """
    Extract aspect-opinion pairs and classify each pair using its
    own clause-specific evidence.

    Returns one record per pair:
    aspect, opinion, evidence, sentence, sentiment, confidence,
    accepted, reason.
    """

    if not isinstance(review, str) or not review.strip():
        raise ValueError("Review text is empty.")

    review = " ".join(review.split())

    if len(review) > MAX_REVIEW_CHARS:
        raise ValueError(
            f"Review is too long ({len(review)} characters; "
            f"limit {MAX_REVIEW_CHARS})."
        )

    module = pipeline_module or load_absa_pipeline()

    # Silence diagnostics from the verified extractor.
    with contextlib.redirect_stdout(io.StringIO()):
        doc = module.nlp(review)
        pairs = module.extract_aspect_opinion_pairs(doc)

    results = []

    for pair in pairs:
        record = {
            "aspect": pair["aspect"],
            "opinion": pair["opinion"],
            "evidence": pair["evidence"],
            "sentence": pair["sentence"],
            "sentiment": None,
            "confidence": None,
            "accepted": False,
            "reason": "",
        }

        try:
            raw = module.classify_aspect_sentiment(
                pair["evidence"],
                pair["aspect"],
            )
            sentiment = map_sentiment(raw["sentiment"])
            confidence = float(raw["confidence"])

        except Exception as error:
            logger.exception(
                "Classification failed for aspect '%s'.",
                pair["aspect"],
            )
            record["reason"] = f"classification_failed: {error}"
            results.append(record)
            continue

        record["sentiment"] = sentiment
        record["confidence"] = confidence

        if confidence >= confidence_threshold:
            record["accepted"] = True
            record["reason"] = "accepted"
        else:
            record["reason"] = "below_confidence_threshold"

        # Precision filters override confidence.
        blocked = rejection_reason(pair)

        if blocked:
            record["accepted"] = False
            record["reason"] = blocked

        results.append(record)

    logger.info(
        "Review analysed: %d pairs, %d accepted.",
        len(results),
        sum(1 for item in results if item["accepted"]),
    )

    return results
