
import pandas as pd
import json
from pathlib import Path

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_ROOT / "data" / "movies" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "movies" / "processed"

MOVIES_FILE = RAW_DIR / "tmdb_5000_movies.csv"
CREDITS_FILE = RAW_DIR / "tmdb_5000_credits.csv"

OUTPUT_FILE = PROCESSED_DIR / "movies_catalogue.csv"


# --------------------------------------------------
# 2. HELPER FUNCTIONS
# --------------------------------------------------

def parse_json_column(value):
    """Convert JSON-like CSV values into Python objects."""

    if pd.isna(value) or not isinstance(value, str):
        return []

    try:
        return json.loads(value)
    except (json.JSONDecodeError, TypeError):
        return []


def extract_names(value):
    """Extract names from genres or keywords."""

    items = parse_json_column(value)
    return [item.get("name", "") for item in items if item.get("name")]


def extract_cast(value, limit=5):
    """Extract the top cast members."""

    items = parse_json_column(value)

    return [
        person.get("name", "")
        for person in items[:limit]
        if person.get("name")
    ]


def extract_director(value):
    """Extract the director's name from crew data."""

    items = parse_json_column(value)

    for person in items:
        if person.get("job") == "Director":
            return person.get("name", "")

    return ""


# --------------------------------------------------
# 3. LOAD DATASETS
# --------------------------------------------------

def build_catalogue():

    print("Loading movie datasets...")

    movies = pd.read_csv(MOVIES_FILE)
    credits = pd.read_csv(CREDITS_FILE)

    print("Movies loaded:", len(movies))
    print("Credits loaded:", len(credits))

    # --------------------------------------------------
    # 4. MERGE MOVIES AND CREDITS
    # --------------------------------------------------

    credits = credits.drop_duplicates(subset=["movie_id"])

    catalogue = movies.merge(
        credits[["movie_id", "cast", "crew"]],
        left_on="id",
        right_on="movie_id",
        how="left"
    )

    # --------------------------------------------------
    # 5. EXTRACT USEFUL INFORMATION
    # --------------------------------------------------

    print("Processing movie metadata...")

    catalogue["genres"] = catalogue["genres"].apply(extract_names)

    catalogue["keywords"] = catalogue["keywords"].apply(extract_names)

    catalogue["cast"] = catalogue["cast"].apply(extract_cast)

    catalogue["director"] = catalogue["crew"].apply(extract_director)

    catalogue["release_date"] = pd.to_datetime(
        catalogue["release_date"],
        errors="coerce"
    )

    catalogue["release_year"] = catalogue["release_date"].dt.year

    catalogue["overview"] = catalogue["overview"].fillna("")

    catalogue["tagline"] = catalogue["tagline"].fillna("")

    catalogue["original_language"] = catalogue[
        "original_language"
    ].fillna("")

    # --------------------------------------------------
    # 6. SELECT RECOMMENDATION-RELEVANT COLUMNS
    # --------------------------------------------------

    selected_columns = [
        "id",
        "title",
        "original_title",
        "overview",
        "tagline",
        "genres",
        "keywords",
        "cast",
        "director",
        "release_date",
        "release_year",
        "runtime",
        "vote_average",
        "vote_count",
        "popularity",
        "original_language"
    ]

    catalogue = catalogue[selected_columns].copy()

    catalogue = catalogue.drop_duplicates(subset=["id"])

    catalogue = catalogue.rename(columns={"id": "tmdb_id"})

    # --------------------------------------------------
    # 7. SAVE PROCESSED CATALOGUE
    # --------------------------------------------------

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    catalogue.to_csv(OUTPUT_FILE, index=False)

    print("\n--------------------------------")
    print("MOVIE CATALOGUE CREATED")
    print("--------------------------------")

    print("Total movies:", len(catalogue))
    print("Output:", OUTPUT_FILE)

    print("\nMissing values:")
    print(catalogue.isnull().sum())

    print("\nSample movies:")

    print(
        catalogue[
            ["tmdb_id", "title", "genres", "release_year"]
        ].head(5).to_string(index=False)
    )


if __name__ == "__main__":
    build_catalogue()
