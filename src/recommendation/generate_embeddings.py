
import pandas as pd
import numpy as np
import json
from pathlib import Path
from sentence_transformers import SentenceTransformer


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CATALOGUE_PATH = (
    PROJECT_ROOT
    / "data"
    / "movies"
    / "processed"
    / "movies_catalogue.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "movies" / "processed"

PLOT_EMBEDDINGS_PATH = OUTPUT_DIR / "plot_embeddings.npy"
METADATA_EMBEDDINGS_PATH = OUTPUT_DIR / "metadata_embeddings.npy"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

BATCH_SIZE = 32


# ==========================================
# 2. HELPER FUNCTIONS
# ==========================================

def parse_list(value):
    """Convert a string representation of a list into a Python list."""

    if not isinstance(value, str) or not value.strip():
        return []

    try:
        result = json.loads(value)

        if isinstance(result, list):
            return result

    except (json.JSONDecodeError, TypeError):
        pass

    try:
        import ast
        result = ast.literal_eval(value)

        if isinstance(result, list):
            return result

    except (ValueError, SyntaxError):
        pass

    return []


def clean_text(value):
    """Safely convert metadata into clean text."""

    if not isinstance(value, str):
        return ""

    return " ".join(value.strip().split())


def build_plot_text(row):
    """Create a text representation focused on movie storyline."""

    overview = clean_text(row["overview"])
    tagline = clean_text(row["tagline"])

    parts = []

    if overview:
        parts.append(f"Plot: {overview}")

    if tagline:
        parts.append(f"Tagline: {tagline}")

    return " ".join(parts)


def build_metadata_text(row):
    """Create a text representation focused on movie metadata."""

    genres = parse_list(row["genres"])
    keywords = parse_list(row["keywords"])
    cast = parse_list(row["cast"])

    director = clean_text(row["director"])

    parts = []

    if genres:
        parts.append("Genres: " + ", ".join(genres))

    if keywords:
        parts.append("Themes and keywords: " + ", ".join(keywords))

    if cast:
        parts.append("Cast: " + ", ".join(cast))

    if director:
        parts.append("Director: " + director)

    return " ".join(parts)


# ==========================================
# 3. MAIN EMBEDDING PIPELINE
# ==========================================

def generate_embeddings():

    print("\nLoading movie catalogue...")

    df = pd.read_csv(
        CATALOGUE_PATH,
        keep_default_na=False
    )

    print("Total movies:", len(df))

    # Build text representations
    print("\nPreparing movie descriptions...")

    plot_texts = df.apply(build_plot_text, axis=1).tolist()

    metadata_texts = df.apply(build_metadata_text, axis=1).tolist()

    # Report empty descriptions
    empty_plot_count = sum(not text.strip() for text in plot_texts)
    empty_metadata_count = sum(not text.strip() for text in metadata_texts)

    print("Empty plot descriptions:", empty_plot_count)
    print("Empty metadata descriptions:", empty_metadata_count)

    # Load embedding model
    print("\nLoading Sentence Transformer model...")

    model = SentenceTransformer(MODEL_NAME)

    # Generate plot embeddings
    print("\nGenerating plot embeddings...")

    plot_embeddings = model.encode(
        plot_texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    # Generate metadata embeddings
    print("\nGenerating metadata embeddings...")

    metadata_embeddings = model.encode(
        metadata_texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    # Save embeddings
    print("\nSaving embeddings...")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    np.save(PLOT_EMBEDDINGS_PATH, plot_embeddings)

    np.save(METADATA_EMBEDDINGS_PATH, metadata_embeddings)

    # Final report
    print("\n================================")
    print("EMBEDDING GENERATION COMPLETE")
    print("================================")

    print("Movies processed:", len(df))
    print("Plot embedding shape:", plot_embeddings.shape)
    print("Metadata embedding shape:", metadata_embeddings.shape)

    print("\nSaved files:")
    print(PLOT_EMBEDDINGS_PATH)
    print(METADATA_EMBEDDINGS_PATH)


if __name__ == "__main__":
    generate_embeddings()
