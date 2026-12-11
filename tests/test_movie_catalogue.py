
import pandas as pd
from pathlib import Path
import ast

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CATALOGUE_PATH = (
    PROJECT_ROOT
    / "data"
    / "movies"
    / "processed"
    / "movies_catalogue.csv"
)


def test_catalogue():
    df = pd.read_csv(CATALOGUE_PATH, keep_default_na=False)

    # Basic checks
    assert len(df) == 4803
    assert df["tmdb_id"].notna().all()
    assert df["title"].notna().all()
    assert df["tmdb_id"].is_unique

    # Metadata checks
    assert df["overview"].notna().all()
    assert df["overview"].map(lambda x: isinstance(x, str)).all()
    empty_overviews = (df["overview"].str.strip() == "").sum()
    print("Movies with empty overviews:", empty_overviews)
    assert df["genres"].notna().all()
    assert df["keywords"].notna().all()

    # Check whether genres are stored as lists
    sample_genres = ast.literal_eval(df.iloc[0]["genres"])
    assert isinstance(sample_genres, list)

    print("\nCATALOGUE VALIDATION PASSED")
    print("Total movies:", len(df))
    print("Unique TMDB IDs:", df["tmdb_id"].nunique())
    print("Unique titles:", df["title"].nunique())


if __name__ == "__main__":
    test_catalogue()
