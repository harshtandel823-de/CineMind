"""
CineMind profile updater.

Turns accepted ABSA pairs (from absa_service.analyse_review) into V2
specific preferences, with:
  - review-level idempotency (processed_reviews ledger)
  - mixed opinions preserved as separate entries
  - evidence stored per preference
  - all-or-nothing updates (changes applied to a copy, saved on success)

Legacy preferences are never modified.
"""

import copy
import hashlib
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent

if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

import specific_preference_profile as sp
from aspect_taxonomy_v2 import normalize_aspect

logger = logging.getLogger("cinemind.profile_updater")

DETERMINERS = {
    "the", "a", "an", "this", "that", "these", "those",
    "some", "its", "his", "her", "their", "my", "our", "your",
}

VALID_SENTIMENTS = {"positive", "negative", "neutral"}

MAX_EVIDENCE_PER_ENTRY = 20

# Profiles that must never be updated by the application.
PROTECTED_USER_IDS = {"test_user_001"}


def compute_review_id(review):
    """Stable ID from case- and whitespace-normalised review text."""

    normalized = " ".join(str(review).lower().split())

    if not normalized:
        raise ValueError("Review text is empty.")

    return hashlib.sha256(
        normalized.encode("utf-8")
    ).hexdigest()[:16]


def clean_phrase(text):
    """Lowercase, trim punctuation, drop leading determiners."""

    text = " ".join(str(text).lower().split())
    text = text.strip(" .,;:!?\"'()[]")

    words = text.split()

    while len(words) > 1 and words[0] in DETERMINERS:
        words.pop(0)

    return " ".join(words)


def build_specific_preference(pair):
    """
    Convert one ABSA pair into category + characteristic.
    Returns None if the pair has no usable aspect or opinion.
    """

    aspect = clean_phrase(pair.get("aspect", ""))
    opinion = clean_phrase(pair.get("opinion", ""))

    if not aspect or not opinion:
        return None

    normalized = normalize_aspect(aspect)
    category = normalized["category"]

    # Aspects outside the taxonomy are filed under their own name
    # instead of one shared catch-all category.
    if category in ("dynamic", "unmapped"):
        category = normalized["normalized_aspect"]

    if not category:
        return None

    return {
        "category": category,
        "characteristic": f"{opinion} {aspect}",
        "aspect": aspect,
        "opinion": opinion,
    }


def apply_review_evidence(profile, review, pairs):
    """
    Apply ABSA pairs from one review to an in-memory V2 profile.

    Returns a summary dict:
        status: "updated" | "duplicate"
        review_id, stored, skipped
    """

    review_id = compute_review_id(review)

    ledger = profile.setdefault("processed_reviews", {})

    if review_id in ledger:
        return {
            "status": "duplicate",
            "review_id": review_id,
            "stored": 0,
            "skipped": 0,
        }

    stored = 0
    skipped = 0
    seen_in_review = set()

    for pair in pairs:

        sentiment = pair.get("sentiment")

        if not pair.get("accepted") or sentiment not in VALID_SENTIMENTS:
            skipped += 1
            continue

        spec = build_specific_preference(pair)

        if spec is None:
            skipped += 1
            continue

        key = sp.create_preference_key(
            spec["category"],
            spec["characteristic"],
        )

        # The same review must not count twice for one entry.
        if (key, sentiment) in seen_in_review:
            skipped += 1
            continue

        seen_in_review.add((key, sentiment))

        sp.add_specific_preference(
            profile,
            spec["category"],
            spec["characteristic"],
            sentiment,
        )

        entry = profile["specific_preferences"][key]

        evidence = entry.setdefault("evidence", [])

        evidence.append({
            "review_id": review_id,
            "aspect": spec["aspect"],
            "opinion": spec["opinion"],
            "evidence": pair.get("evidence", ""),
            "sentiment": sentiment,
            "confidence": round(
                float(pair.get("confidence") or 0.0), 4
            ),
        })

        del evidence[:-MAX_EVIDENCE_PER_ENTRY]

        stored += 1

    ledger[review_id] = {
        "processed_at": datetime.now(timezone.utc).isoformat(
            timespec="seconds"
        ),
        "pairs_total": len(pairs),
        "pairs_stored": stored,
        "pairs_skipped": skipped,
    }

    return {
        "status": "updated",
        "review_id": review_id,
        "stored": stored,
        "skipped": skipped,
    }


def update_profile_from_review(user_id, review, pairs):
    """
    Load the user's V2 profile, apply the review evidence to a copy,
    and persist it only if the whole update succeeded.

    Returns (profile, summary).
    """

    if user_id in PROTECTED_USER_IDS:
        raise ValueError(
            f"Profile '{user_id}' is protected and cannot be updated."
        )

    profile = sp.load_extended_profile(user_id)

    if profile.get("schema_version") != 2:
        raise ValueError("Unsupported preference profile schema.")

    working = copy.deepcopy(profile)

    summary = apply_review_evidence(working, review, pairs)

    if summary["status"] == "updated":
        sp.save_extended_profile(user_id, working)

        logger.info(
            "Profile '%s' updated: %d stored, %d skipped.",
            user_id,
            summary["stored"],
            summary["skipped"],
        )

        return working, summary

    logger.info(
        "Review %s already processed for '%s'; no changes.",
        summary["review_id"],
        user_id,
    )

    return profile, summary