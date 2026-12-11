
import numpy as np
import pandas as pd
from pathlib import Path


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "movies" / "processed"

CATALOGUE_PATH = DATA_DIR / "movies_catalogue.csv"
PLOT_PATH = DATA_DIR / "plot_embeddings.npy"
METADATA_PATH = DATA_DIR / "metadata_embeddings.npy"


def test_similarity(movie_title, top_n=10):

    # Load catalogue and embeddings
    movies = pd.read_csv(CATALOGUE_PATH, keep_default_na=False)

    plot_embeddings = np.load(PLOT_PATH)
    metadata_embeddings = np.load(METADATA_PATH)

    # Verify alignment
    assert len(movies) == len(plot_embeddings)
    assert len(movies) == len(metadata_embeddings)

    # Find movie
    matches = movies[
        movies["title"].str.casefold() == movie_title.casefold()
    ]

    if matches.empty:
        print("Movie not found:", movie_title)
        return

    if len(matches) > 1:
        print("Multiple movies found:")
        print(matches[["tmdb_id", "title", "release_year"]].to_string(index=False))
        print("\nUsing the first matching movie.")

    movie_index = matches.index[0]

    print("\nSelected movie:", movies.loc[movie_index, "title"])

    # Calculate plot similarity
    plot_scores = plot_embeddings @ plot_embeddings[movie_index]

    # Calculate metadata similarity
    metadata_scores = (
        metadata_embeddings @ metadata_embeddings[movie_index]
    )

    # Exclude the selected movie itself
    plot_scores[movie_index] = -1
    metadata_scores[movie_index] = -1

    # Get top recommendations
    plot_indices = np.argsort(plot_scores)[::-1][:top_n]
    metadata_indices = np.argsort(metadata_scores)[::-1][:top_n]

    print("\n================================")
    print("TOP PLOT-SIMILAR MOVIES")
    print("================================")

    for rank, idx in enumerate(plot_indices, start=1):
        print(
            f"{rank}. {movies.iloc[idx]['title']} "
            f"({movies.iloc[idx]['release_year']}) "
            f"| Similarity: {plot_scores[idx]:.4f}"
        )

    print("\n================================")
    print("TOP METADATA-SIMILAR MOVIES")
    print("================================")

    for rank, idx in enumerate(metadata_indices, start=1):
        print(
            f"{rank}. {movies.iloc[idx]['title']} "
            f"({movies.iloc[idx]['release_year']}) "
            f"| Similarity: {metadata_scores[idx]:.4f}"
        )


if __name__ == "__main__":
    test_similarity("The Dark Knight", top_n=10)
