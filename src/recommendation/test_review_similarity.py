
import numpy as np
import pandas as pd
from pathlib import Path
from sentence_transformers import SentenceTransformer

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "movies" / "processed"

CATALOGUE_PATH = DATA_DIR / "movies_catalogue.csv"
PLOT_PATH = DATA_DIR / "plot_embeddings.npy"
METADATA_PATH = DATA_DIR / "metadata_embeddings.npy"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Sample user review
REVIEW = """
I loved the espionage, undercover operations, suspense
and political storyline. However, I felt the action
sequences were unnecessarily long.
"""


def recommend_from_review(review, top_n=10):

    print("Loading movie catalogue and embeddings...")

    movies = pd.read_csv(CATALOGUE_PATH, keep_default_na=False)
    plot_embeddings = np.load(PLOT_PATH)
    metadata_embeddings = np.load(METADATA_PATH)

    assert len(movies) == len(plot_embeddings)
    assert len(movies) == len(metadata_embeddings)

    print("Loading sentence transformer model...")

    model = SentenceTransformer(MODEL_NAME)

    print("\nGenerating review embedding...")

    review_embedding = model.encode(
        [review],
        normalize_embeddings=True
    )[0]

    # Calculate similarity
    plot_scores = plot_embeddings @ review_embedding
    metadata_scores = metadata_embeddings @ review_embedding

    # Exclude movies with empty descriptions
    valid_plot = (
        movies["overview"].str.strip().ne("")
        | movies["tagline"].str.strip().ne("")
    ).to_numpy()

    valid_metadata = (
        movies["genres"].str.strip().ne("[]")
        | movies["keywords"].str.strip().ne("[]")
        | movies["cast"].str.strip().ne("[]")
        | movies["director"].str.strip().ne("")
    ).to_numpy()

    plot_scores[~valid_plot] = -1
    metadata_scores[~valid_metadata] = -1

    plot_indices = np.argsort(plot_scores)[::-1][:top_n]
    metadata_indices = np.argsort(metadata_scores)[::-1][:top_n]

    print("\n================================")
    print("TOP MOVIES MATCHING REVIEW - PLOT")
    print("================================")

    for rank, idx in enumerate(plot_indices, start=1):
        print(
            f"{rank}. {movies.iloc[idx]['title']} "
            f"({movies.iloc[idx]['release_year']}) "
            f"| Similarity: {plot_scores[idx]:.4f}"
        )

    print("\n================================")
    print("TOP MOVIES MATCHING REVIEW - METADATA")
    print("================================")

    for rank, idx in enumerate(metadata_indices, start=1):
        print(
            f"{rank}. {movies.iloc[idx]['title']} "
            f"({movies.iloc[idx]['release_year']}) "
            f"| Similarity: {metadata_scores[idx]:.4f}"
        )


if __name__ == "__main__":
    recommend_from_review(REVIEW, top_n=10)
