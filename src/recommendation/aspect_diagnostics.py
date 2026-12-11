
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data" / "movies" / "processed"

CATALOGUE_PATH = DATA_DIR / "movies_catalogue.csv"
PLOT_PATH = DATA_DIR / "plot_embeddings.npy"
METADATA_PATH = DATA_DIR / "metadata_embeddings.npy"

PROFILE_PATH = DATA_DIR / "user_profiles" / "test_user_001.json"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

ASPECTS = [
    "acting",
    "suspense",
    "cinematography",
    "music",
    "action",
    "story",
    "visual effects"
]

NEGATIVE_PENALTY = 0.65


# ==========================================
# LOAD DATA
# ==========================================

def load_data():

    movies = pd.read_csv(
        CATALOGUE_PATH,
        keep_default_na=False
    )

    plot_embeddings = np.load(PLOT_PATH)
    metadata_embeddings = np.load(METADATA_PATH)

    with open(PROFILE_PATH, "r", encoding="utf-8") as file:
        profile = json.load(file)

    if not (
        len(movies) == len(plot_embeddings)
        == len(metadata_embeddings)
    ):
        raise ValueError("Catalogue and embedding sizes do not match.")

    return movies, plot_embeddings, metadata_embeddings, profile


# ==========================================
# ASPECT SIMILARITY
# ==========================================

def calculate_diagnostics(
    movies,
    plot_embeddings,
    metadata_embeddings,
    profile,
    model
):

    descriptions = [
        f"A movie featuring {aspect}."
        for aspect in ASPECTS
    ]

    aspect_embeddings = model.encode(
        descriptions,
        normalize_embeddings=True
    )

    plot_scores = cosine_similarity(
        plot_embeddings,
        aspect_embeddings
    )

    metadata_scores = cosine_similarity(
        metadata_embeddings,
        aspect_embeddings
    )

    positive_weights = np.array([
        profile["preferences"].get(aspect, {}).get("positive", 0)
        for aspect in ASPECTS
    ], dtype=float)

    negative_weights = np.array([
        profile["preferences"].get(aspect, {}).get("negative", 0)
        for aspect in ASPECTS
    ], dtype=float)

    combined_scores = (
        0.65 * plot_scores + 0.35 * metadata_scores
    )

    positive_total = positive_weights.sum()
    negative_total = negative_weights.sum()

    positive_score = (
        combined_scores @ positive_weights / positive_total
        if positive_total > 0
        else np.zeros(len(movies))
    )

    negative_score = (
        combined_scores @ negative_weights / negative_total
        if negative_total > 0
        else np.zeros(len(movies))
    )

    final_score = (
        positive_score - NEGATIVE_PENALTY * negative_score
    )

    valid_mask = (
        movies["overview"].astype(str).str.strip() != ""
    )

    results = movies.copy()
    results["positive_score"] = positive_score
    results["negative_score"] = negative_score
    results["final_score"] = final_score

    results = results.loc[valid_mask].sort_values(
        "final_score",
        ascending=False
    )

    return (
        results.head(5),
        plot_scores,
        metadata_scores,
        combined_scores
    )


# ==========================================
# DISPLAY ASPECT DIAGNOSTICS
# ==========================================

def display_diagnostics(
    top_movies,
    plot_scores,
    metadata_scores,
    combined_scores,
    movies
):

    print("\nCINEMIND ASPECT DIAGNOSTICS")
    print("=" * 75)

    for rank, (index, movie) in enumerate(
        top_movies.iterrows(), start=1
    ):

        position = movies.index.get_loc(index)

        print(f"\n{rank}. {movie['title']}")
        print("-" * 75)

        print(
            f"Positive Score: {movie['positive_score']:.4f}"
        )
        print(
            f"Negative Score: {movie['negative_score']:.4f}"
        )
        print(
            f"Final Score: {movie['final_score']:.4f}"
        )

        print("\nASPECT-WISE SIMILARITY")

        for i, aspect in enumerate(ASPECTS):

            print(
                f"{aspect:<20} | "
                f"Plot: {plot_scores[position, i]:.4f} | "
                f"Metadata: {metadata_scores[position, i]:.4f} | "
                f"Combined: {combined_scores[position, i]:.4f}"
            )


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    print("\nLoading CineMind diagnostic data...")

    movies, plot_embeddings, metadata_embeddings, profile = load_data()

    print("Loading Sentence Transformer...")

    model = SentenceTransformer(MODEL_NAME)

    print("\nCalculating aspect-level similarities...")

    (
        top_movies,
        plot_scores,
        metadata_scores,
        combined_scores
    ) = calculate_diagnostics(
        movies,
        plot_embeddings,
        metadata_embeddings,
        profile,
        model
    )

    display_diagnostics(
        top_movies,
        plot_scores,
        metadata_scores,
        combined_scores,
        movies
    )

    print("\nDiagnostic analysis completed.")
