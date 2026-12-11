
import ast
import json
from pathlib import Path

import pandas as pd


# ==================================================
# CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data" / "movies" / "processed"

INPUT_PATH = DATA_DIR / "movies_catalogue.csv"

OUTPUT_PATH = DATA_DIR / "movie_features.csv"


# ==================================================
# HELPER FUNCTIONS
# ==================================================

def parse_list(value):
    """Safely parse a string representation of a list."""

    if not isinstance(value, str) or not value.strip():
        return []

    try:
        result = ast.literal_eval(value)

        if isinstance(result, list):
            return [
                str(item).strip()
                for item in result
                if str(item).strip()
            ]

    except (ValueError, SyntaxError):
        pass

    return []


def clean_text(value):
    """Normalize whitespace in text fields."""

    if not isinstance(value, str):
        return ""

    return " ".join(value.strip().split())


def normalize_list(items):
    """Normalize list values for consistent matching."""

    return list(dict.fromkeys(
        item.lower().strip()
        for item in items
        if item.strip()
    ))


# ==================================================
# BUILD STRUCTURED FEATURES
# ==================================================

def build_movie_features(row):

    genres = parse_list(row["genres"])
    keywords = parse_list(row["keywords"])
    cast = parse_list(row["cast"])

    director = clean_text(row["director"])
    overview = clean_text(row["overview"])
    tagline = clean_text(row["tagline"])

    return {
        "catalogue_row": row.name,
        "tmdb_id": row["tmdb_id"],
        "title": clean_text(row["title"]),

        "genres": json.dumps(
            normalize_list(genres),
            ensure_ascii=False
        ),

        "keywords": json.dumps(
            normalize_list(keywords),
            ensure_ascii=False
        ),

        "cast": json.dumps(
            normalize_list(cast),
            ensure_ascii=False
        ),

        "director": director,

        "overview": overview,

        "tagline": tagline,

        "release_year": row["release_year"],

        "runtime": row["runtime"],

        "vote_average": row["vote_average"],

        "vote_count": row["vote_count"],

        "original_language": row["original_language"],

        "has_overview": bool(overview),

        "has_keywords": bool(keywords),

        "has_cast": bool(cast),

        "has_director": bool(director)
    }


# ==================================================
# MAIN PIPELINE
# ==================================================

def main():

    print("\nCINEMIND - MOVIE FEATURE BUILDER")
    print("=" * 60)

    print("\nLoading original movie catalogue...")

    movies = pd.read_csv(
        INPUT_PATH,
        keep_default_na=False
    )

    print("Movies loaded:", len(movies))

    print("\nExtracting structured movie features...")

    feature_records = [
        build_movie_features(row)
        for _, row in movies.iterrows()
    ]

    features = pd.DataFrame(feature_records)

    # Preserve catalogue alignment.
    if not features["catalogue_row"].tolist() == list(range(len(movies))):
        raise ValueError("Movie row alignment has changed.")

    if features["tmdb_id"].tolist() != movies["tmdb_id"].tolist():
        raise ValueError("TMDB ID alignment validation failed.")

    print("\nFeature extraction completed.")

    print("Movies processed:", len(features))
    print("Movies with overview:", features["has_overview"].sum())
    print("Movies with keywords:", features["has_keywords"].sum())
    print("Movies with cast:", features["has_cast"].sum())
    print("Movies with director:", features["has_director"].sum())

    print("\nSaving structured features...")

    features.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8"
    )

    print("\nSaved:", OUTPUT_PATH)

    print("\nFirst five movie records:")

    for _, movie in features.head(5).iterrows():

        print("\nMovie:", movie["title"])
        print("Genres:", movie["genres"])
        print("Keywords:", movie["keywords"])
        print("Director:", movie["director"])

    print("\n" + "=" * 60)
    print("FEATURE EXTRACTION SUCCESSFUL")


if __name__ == "__main__":
    main()
