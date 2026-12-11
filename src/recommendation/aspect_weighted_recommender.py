
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# ==================================================
# CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data" / "movies" / "processed"

CATALOGUE_PATH = DATA_DIR / "movies_catalogue.csv"
PLOT_EMBEDDINGS_PATH = DATA_DIR / "plot_embeddings.npy"
METADATA_EMBEDDINGS_PATH = DATA_DIR / "metadata_embeddings.npy"

PROFILE_PATH = (
    DATA_DIR / "user_profiles" / "test_user_001.json"
)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

PLOT_WEIGHT = 0.65
METADATA_WEIGHT = 0.35

NEGATIVE_PENALTY = 0.65

TOP_N = 10


# ==================================================
# LOAD PROJECT DATA
# ==================================================

def load_data():

    movies = pd.read_csv(
        CATALOGUE_PATH,
        keep_default_na=False
    )

    plot_embeddings = np.load(PLOT_EMBEDDINGS_PATH)
    metadata_embeddings = np.load(METADATA_EMBEDDINGS_PATH)

    with open(PROFILE_PATH, "r", encoding="utf-8") as file:
        profile = json.load(file)

    if len(movies) != len(plot_embeddings):
        raise ValueError("Movie and plot embedding counts do not match.")

    if len(movies) != len(metadata_embeddings):
        raise ValueError("Movie and metadata embedding counts do not match.")

    return movies, plot_embeddings, metadata_embeddings, profile


# ==================================================
# CREATE ASPECT DESCRIPTIONS
# ==================================================

def create_aspect_description(aspect):

    return f"A movie featuring {aspect}."


# ==================================================
# CALCULATE SIMILARITY FOR EACH ASPECT
# ==================================================

def calculate_aspect_similarity(
    aspect,
    movies,
    plot_embeddings,
    metadata_embeddings,
    model
):

    description = create_aspect_description(aspect)

    aspect_embedding = model.encode(
        [description],
        normalize_embeddings=True
    )

    plot_scores = cosine_similarity(
        plot_embeddings,
        aspect_embedding
    ).flatten()

    metadata_scores = cosine_similarity(
        metadata_embeddings,
        aspect_embedding
    ).flatten()

    combined_scores = (
        PLOT_WEIGHT * plot_scores
        + METADATA_WEIGHT * metadata_scores
    )

    return combined_scores


# ==================================================
# BUILD ASPECT-WISE PREFERENCE SCORES
# ==================================================

def calculate_personalized_scores(
    movies,
    plot_embeddings,
    metadata_embeddings,
    profile,
    model
):

    positive_scores = np.zeros(len(movies))
    negative_scores = np.zeros(len(movies))

    positive_weight_total = 0
    negative_weight_total = 0

    positive_aspect_scores = {}
    negative_aspect_scores = {}

    for aspect, details in profile["preferences"].items():

        positive_count = details["positive"]
        negative_count = details["negative"]

        if positive_count > 0:

            scores = calculate_aspect_similarity(
                aspect,
                movies,
                plot_embeddings,
                metadata_embeddings,
                model
            )

            positive_scores += scores * positive_count
            positive_weight_total += positive_count

            positive_aspect_scores[aspect] = (
                scores,
                positive_count
            )

        if negative_count > 0:

            scores = calculate_aspect_similarity(
                aspect,
                movies,
                plot_embeddings,
                metadata_embeddings,
                model
            )

            negative_scores += scores * negative_count
            negative_weight_total += negative_count

            negative_aspect_scores[aspect] = (
                scores,
                negative_count
            )

    if positive_weight_total > 0:
        positive_scores /= positive_weight_total

    if negative_weight_total > 0:
        negative_scores /= negative_weight_total

    final_scores = (
        positive_scores
        - NEGATIVE_PENALTY * negative_scores
    )

    return (
        positive_scores,
        negative_scores,
        final_scores,
        positive_aspect_scores,
        negative_aspect_scores
    )


# ==================================================
# GENERATE RECOMMENDATIONS
# ==================================================

def recommend_movies(
    movies,
    plot_embeddings,
    metadata_embeddings,
    profile,
    model,
    top_n=TOP_N
):

    (
        positive_scores,
        negative_scores,
        final_scores,
        positive_aspect_scores,
        negative_aspect_scores
    ) = calculate_personalized_scores(
        movies,
        plot_embeddings,
        metadata_embeddings,
        profile,
        model
    )

    results = movies.copy()

    results["positive_score"] = positive_scores
    results["negative_score"] = negative_scores
    results["recommendation_score"] = final_scores

    # Exclude movies without plot descriptions
    valid_mask = (
        results["overview"].astype(str).str.strip() != ""
    )

    results = results.loc[valid_mask].copy()

    results = results.sort_values(
        by="recommendation_score",
        ascending=False
    )

    recommendations = results.head(top_n).copy()

    # Find the strongest aspect matches for each movie
    for index, movie in recommendations.iterrows():

        movie_position = movies.index.get_loc(index)

        positive_matches = []

        for aspect, (scores, count) in positive_aspect_scores.items():

            positive_matches.append(
                (aspect, float(scores[movie_position]))
            )

        negative_matches = []

        for aspect, (scores, count) in negative_aspect_scores.items():

            negative_matches.append(
                (aspect, float(scores[movie_position]))
            )

        positive_matches.sort(
            key=lambda item: item[1],
            reverse=True
        )

        negative_matches.sort(
            key=lambda item: item[1],
            reverse=True
        )

        recommendations.at[index, "liked_matches"] = ", ".join(
            aspect for aspect, score in positive_matches[:3]
        )

        recommendations.at[index, "disliked_matches"] = ", ".join(
            aspect for aspect, score in negative_matches[:3]
        )

    return recommendations


# ==================================================
# MAIN
# ==================================================

if __name__ == "__main__":

    print("\nCINEMIND ASPECT-WEIGHTED RECOMMENDER")
    print("=" * 70)

    print("\nLoading movie catalogue and user profile...")

    (
        movies,
        plot_embeddings,
        metadata_embeddings,
        profile
    ) = load_data()

    print(f"Movies loaded: {len(movies)}")

    print("\nLoading Sentence Transformer...")

    model = SentenceTransformer(MODEL_NAME)

    print("\nCalculating individual aspect similarities...")

    recommendations = recommend_movies(
        movies,
        plot_embeddings,
        metadata_embeddings,
        profile,
        model,
        TOP_N
    )

    print("\nTOP PERSONALIZED RECOMMENDATIONS")
    print("=" * 70)

    for rank, (_, movie) in enumerate(
        recommendations.iterrows(),
        start=1
    ):

        print(f"\n{rank}. {movie['title']}")

        print(
            f"   Release Date: "
            f"{movie.get('release_date', 'N/A')}"
        )

        print(
            f"   Final Score: "
            f"{movie['recommendation_score']:.4f}"
        )

        print(
            f"   Positive Score: "
            f"{movie['positive_score']:.4f}"
        )

        print(
            f"   Negative Score: "
            f"{movie['negative_score']:.4f}"
        )

        print(
            f"   Positive Aspect Matches: "
            f"{movie['liked_matches']}"
        )

        print(
            f"   Negative Aspect Matches: "
            f"{movie['disliked_matches']}"
        )

    print("\n" + "=" * 70)
    print("Recommendation generation completed.")
