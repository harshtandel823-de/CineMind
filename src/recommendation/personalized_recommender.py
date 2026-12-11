
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data" / "movies" / "processed"

CATALOGUE_PATH = DATA_DIR / "movies_catalogue.csv"
PLOT_EMBEDDINGS_PATH = DATA_DIR / "plot_embeddings.npy"
METADATA_EMBEDDINGS_PATH = DATA_DIR / "metadata_embeddings.npy"

PROFILE_PATH = (
    DATA_DIR / "user_profiles" / "test_user_001.json"
)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

def load_data():

    movies = pd.read_csv(
        CATALOGUE_PATH,
        keep_default_na=False
    )

    plot_embeddings = np.load(PLOT_EMBEDDINGS_PATH)
    metadata_embeddings = np.load(METADATA_EMBEDDINGS_PATH)

    with open(PROFILE_PATH, "r", encoding="utf-8") as file:
        profile = json.load(file)

    return movies, plot_embeddings, metadata_embeddings, profile


# --------------------------------------------------
# GENERATE PREFERENCE EMBEDDINGS
# --------------------------------------------------

def generate_preference_vectors(profile, model):

    liked_aspects = []
    disliked_aspects = []

    for aspect, details in profile["preferences"].items():

        positive = details["positive"]
        negative = details["negative"]

        if positive > 0:
            liked_aspects.append(aspect)

        if negative > 0:
            disliked_aspects.append(aspect)

    liked_vector = None
    disliked_vector = None

    if liked_aspects:
        liked_vector = model.encode(
            liked_aspects,
            normalize_embeddings=True
        ).mean(axis=0)

    if disliked_aspects:
        disliked_vector = model.encode(
            disliked_aspects,
            normalize_embeddings=True
        ).mean(axis=0)

    return liked_vector, disliked_vector


# --------------------------------------------------
# CALCULATE RECOMMENDATION SCORES
# --------------------------------------------------

def recommend_movies(
    movies,
    plot_embeddings,
    metadata_embeddings,
    profile,
    model,
    top_n=10
):

    liked_vector, disliked_vector = generate_preference_vectors(
        profile, model
    )

    if liked_vector is None and disliked_vector is None:
        raise ValueError("No user preferences available.")

    # Similarity to positive preferences
    if liked_vector is not None:

        plot_positive = cosine_similarity(
            plot_embeddings, liked_vector.reshape(1, -1)
        ).flatten()

        metadata_positive = cosine_similarity(
            metadata_embeddings, liked_vector.reshape(1, -1)
        ).flatten()

        positive_score = (
            0.65 * plot_positive +
            0.35 * metadata_positive
        )

    else:
        positive_score = np.zeros(len(movies))

    # Similarity to negative preferences
    if disliked_vector is not None:

        plot_negative = cosine_similarity(
            plot_embeddings, disliked_vector.reshape(1, -1)
        ).flatten()

        metadata_negative = cosine_similarity(
            metadata_embeddings, disliked_vector.reshape(1, -1)
        ).flatten()

        negative_score = (
            0.65 * plot_negative +
            0.35 * metadata_negative
        )

    else:
        negative_score = np.zeros(len(movies))

    # Combined personalization score
    final_scores = positive_score - 0.70 * negative_score

    results = movies.copy()

    results["positive_score"] = positive_score
    results["negative_score"] = negative_score
    results["recommendation_score"] = final_scores

    # Exclude movies without meaningful plot descriptions
    results = results[
        results["overview"].astype(str).str.strip() != ""
    ]

    results = results.sort_values(
        by="recommendation_score",
        ascending=False
    )

    return results.head(top_n)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":

    print("\nCINEMIND PERSONALIZED RECOMMENDATIONS")
    print("=" * 65)

    print("\nLoading movie catalogue and preference profile...")

    movies, plot_embeddings, metadata_embeddings, profile = load_data()

    print("Loading sentence transformer...")

    model = SentenceTransformer(MODEL_NAME)

    print("\nGenerating personalized recommendations...")

    recommendations = recommend_movies(
        movies,
        plot_embeddings,
        metadata_embeddings,
        profile,
        model,
        top_n=10
    )

    print("\nTOP 10 RECOMMENDED MOVIES")
    print("=" * 65)

    for index, (_, movie) in enumerate(
        recommendations.iterrows(), start=1
    ):

        print(f"\n{index}. {movie['title']}")
        print(f"   Year: {movie.get('release_date', 'N/A')}")
        print(
            f"   Recommendation Score: "
            f"{movie['recommendation_score']:.4f}"
        )
        print(
            f"   Positive Match: "
            f"{movie['positive_score']:.4f}"
        )
        print(
            f"   Negative Match: "
            f"{movie['negative_score']:.4f}"
        )
