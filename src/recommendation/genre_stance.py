
"""
CineMind category-level genre stance.

Pools user evidence per aspect category (legacy + specific),
calculates a shrunken net stance, and converts it into a
soft score adjustment for movies in mapped catalogue genres.

No hard movie exclusions are performed.
"""

import json
import logging
import sys
from pathlib import Path

import numpy as np


# ============================================================
# IMPORT TAXONOMY
# ============================================================

MODULE_DIR = Path(__file__).resolve().parent

if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from aspect_taxonomy_v2 import normalize_aspect


logger = logging.getLogger("cinemind.genre_stance")


# ============================================================
# CONFIGURATION
# ============================================================

# Only map categories that have a matching catalogue genre.
CATEGORY_GENRE_MAP = {
    "action": ["action"],
    "comedy": ["comedy"],
}

# Specific preferences are weaker evidence about an entire genre.
SPECIFIC_EVIDENCE_WEIGHT = 0.5

# Shrinkage prevents limited evidence from creating extreme stances.
SHRINKAGE_K = 2.0

# Conservative initial adjustment:
# 0.5 standard deviations per unit of category stance.
ADJUSTMENT_Z_PER_STANCE = 0.5


# ============================================================
# PARSE STRUCTURED VALUES
# ============================================================

def _parse_list(value):

    try:
        result = (
            json.loads(value)
            if isinstance(value, str)
            else value
        )

    except (json.JSONDecodeError, TypeError):
        return []

    return result if isinstance(result, list) else []


# ============================================================
# AGGREGATE CATEGORY EVIDENCE
# ============================================================

def aggregate_category_evidence(profile):
    """
    Return category-level positive and negative evidence.

    Legacy evidence has weight 1.0.
    Specific evidence has weight 0.5.
    """

    totals = {}

    def add(category, positive, negative, factor):

        if not category:
            return

        entry = totals.setdefault(
            category,
            {
                "positive": 0.0,
                "negative": 0.0
            }
        )

        entry["positive"] += factor * positive
        entry["negative"] += factor * negative

    # --------------------------------------------------------
    # Legacy preferences
    # --------------------------------------------------------

    for aspect, details in profile.get(
        "legacy_preferences", {}
    ).items():

        normalized = normalize_aspect(aspect)
        category = normalized["category"]

        if category in ("dynamic", "unmapped"):
            category = normalized["normalized_aspect"]

        add(
            category,
            int(details.get("positive", 0)),
            int(details.get("negative", 0)),
            1.0
        )

    # --------------------------------------------------------
    # Specific preferences
    # --------------------------------------------------------

    for details in profile.get(
        "specific_preferences", {}
    ).values():

        add(
            str(details.get("category", "")).strip().lower(),
            int(details.get("positive", 0)),
            int(details.get("negative", 0)),
            SPECIFIC_EVIDENCE_WEIGHT
        )

    return totals


# ============================================================
# COMPUTE SHRUNKEN CATEGORY STANCES
# ============================================================

def compute_stances(totals):
    """
    Calculate a shrunken net stance between -1 and +1.

    Positive stance means preference.
    Negative stance means dislike.
    """

    stances = {}

    for category, entry in totals.items():

        positive = entry["positive"]
        negative = entry["negative"]

        n = positive + negative

        if n <= 0:
            continue

        raw = (positive - negative) / n

        stance = raw * n / (n + SHRINKAGE_K)

        stances[category] = {
            "positive": positive,
            "negative": negative,
            "n": n,
            "raw": raw,
            "stance": stance
        }

    return stances


# ============================================================
# COMPUTE GENRE SCORE ADJUSTMENTS
# ============================================================

def compute_genre_signal(profile, features):
    """
    Return:
        adjustment_z: one adjustment value per movie
        report: category stance and applied adjustments

    Negative stance lowers movies in the mapped genre.
    Positive stance raises movies in the mapped genre.

    No movies are excluded.
    """

    totals = aggregate_category_evidence(profile)

    stances = compute_stances(totals)

    if "genres" not in features.columns:
        raise ValueError(
            "Features dataframe must contain a genres column."
        )

    genre_sets = [
        {
            str(genre).strip().lower()
            for genre in _parse_list(value)
        }
        for value in features["genres"]
    ]

    adjustment = np.zeros(
        len(features),
        dtype=float
    )

    applied = []

    # --------------------------------------------------------
    # Apply only explicitly mapped categories
    # --------------------------------------------------------

    for category, genres in CATEGORY_GENRE_MAP.items():

        info = stances.get(category)

        if not info or info["stance"] == 0:
            continue

        wanted = set(genres)

        mask = np.array([
            bool(movie_genres & wanted)
            for movie_genres in genre_sets
        ])

        delta = (
            ADJUSTMENT_Z_PER_STANCE
            * info["stance"]
        )

        adjustment[mask] += delta

        applied.append({
            "category": category,
            "genres": genres,
            "stance": info["stance"],
            "adjustment_z": delta,
            "movies_affected": int(mask.sum())
        })

    logger.info(
        "Genre signals applied: %d",
        len(applied)
    )

    return adjustment, {
        "stances": stances,
        "applied": applied
    }

