
"""Read-only schema inspection of the movie data and aspect taxonomy."""

import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "recommendation"))

import v2_personalized_recommender as v2
from aspect_taxonomy_v2 import ASPECT_LOOKUP

DATA = ROOT / "data" / "movies" / "processed"


def short(value, limit=70):
    text = str(value).replace("\n", " ")
    return text if len(text) <= limit else text[:limit] + "..."


frames = {}

for name in ("movies_catalogue.csv", "movie_features.csv"):
    df = pd.read_csv(DATA / name, keep_default_na=False)
    frames[name] = df

    print(f"\n=== {name}: {len(df)} rows ===")
    print("-" * 70)

    for column in df.columns:
        numeric = pd.to_numeric(df[column], errors="coerce")

        if numeric.notna().mean() > 0.9 and column not in ("tmdb_id", "id"):
            print(
                f"{column:<24} numeric  min={numeric.min():g}  "
                f"median={numeric.median():g}  max={numeric.max():g}  "
                f"zeros={(numeric == 0).sum()}  missing={numeric.isna().sum()}"
            )
        else:
            print(f"{column:<24} text     e.g. {short(df[column].iloc[0])}")

features = frames["movie_features.csv"]

for column in ("genres", "keywords"):

    if column not in features.columns:
        print(f"\n(no '{column}' column in movie_features.csv)")
        continue

    counter = Counter()

    for value in features[column]:
        counter.update(
            str(item).lower()
            for item in v2.parse_json_list(value)
        )

    print(f"\n=== {column}: {len(counter)} distinct values ===")

    for value, count in counter.most_common(
        25 if column == "genres" else 15
    ):
        print(f"{count:>5} ({count / len(features):>5.1%})  {value}")

categories = Counter(ASPECT_LOOKUP.values())

print(
    f"\n=== taxonomy: {len(ASPECT_LOOKUP)} aspect terms "
    f"in {len(categories)} categories ==="
)

for category, count in categories.most_common():
    print(f"{count:>4}  {category}")

print("\nInspection finished. Nothing was saved.")
