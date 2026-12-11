
import random
import re
import hashlib
from pathlib import Path

import pandas as pd


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

DATASET_DIR = Path("data/large_movie_review_dataset")

OUTPUT_DIR = Path("data/evaluation")
OUTPUT_FILE = OUTPUT_DIR / "absa_sampled_reviews.csv"

RANDOM_SEED = 42
SAMPLES_PER_CLASS = 30

CLASSES = ["pos", "neg"]


# --------------------------------------------------
# 2. TEXT NORMALIZATION
# --------------------------------------------------

def normalize_review(text):
    """Normalize text for duplicate detection."""

    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"<br\s*/?>", " ", text)

    return text.strip()


def review_hash(text):
    """Generate a stable hash for review deduplication."""

    normalized = normalize_review(text)

    return hashlib.sha256(
        normalized.encode("utf-8")
    ).hexdigest()


# --------------------------------------------------
# 3. LOAD TRAINING REVIEW HASHES
# --------------------------------------------------

def get_training_hashes():

    hashes = set()

    print("Checking training reviews for duplicates...")

    for sentiment in CLASSES:

        folder = DATASET_DIR / "train" / sentiment

        for file_path in folder.glob("*.txt"):

            text = file_path.read_text(
                encoding="utf-8",
                errors="replace"
            )

            hashes.add(review_hash(text))

    print(f"Unique training review hashes: {len(hashes)}")

    return hashes


# --------------------------------------------------
# 4. COLLECT ELIGIBLE TEST REVIEWS
# --------------------------------------------------

def collect_test_reviews(training_hashes):

    eligible = {
        "pos": [],
        "neg": []
    }

    excluded_duplicates = 0

    print("\nCollecting test reviews...")

    for sentiment in CLASSES:

        folder = DATASET_DIR / "test" / sentiment

        for file_path in folder.glob("*.txt"):

            text = file_path.read_text(
                encoding="utf-8",
                errors="replace"
            ).strip()

            if not text:
                continue

            current_hash = review_hash(text)

            # Exclude reviews appearing in training data.
            if current_hash in training_hashes:
                excluded_duplicates += 1
                continue

            eligible[sentiment].append({
                "review_id": file_path.name,
                "source_label": sentiment,
                "review_text": text,
                "review_hash": current_hash
            })

    print(
        "Cross-split duplicate reviews excluded:",
        excluded_duplicates
    )

    return eligible


# --------------------------------------------------
# 5. REPRODUCIBLE SAMPLING
# --------------------------------------------------

def sample_reviews(eligible):

    rng = random.Random(RANDOM_SEED)

    selected = []

    for sentiment in CLASSES:

        candidates = eligible[sentiment]

        if len(candidates) < SAMPLES_PER_CLASS:
            raise ValueError(
                f"Not enough eligible {sentiment} reviews. "
                f"Available: {len(candidates)}"
            )

        sampled = rng.sample(
            candidates,
            SAMPLES_PER_CLASS
        )

        selected.extend(sampled)

    # Shuffle the combined sample reproducibly.
    rng.shuffle(selected)

    return selected


# --------------------------------------------------
# 6. SAVE REVIEW SAMPLE
# --------------------------------------------------

def main():

    print("=" * 55)
    print("CINEMIND ABSA REVIEW SAMPLER")
    print("=" * 55)

    training_hashes = get_training_hashes()

    eligible = collect_test_reviews(training_hashes)

    print("\nEligible test reviews:")

    for sentiment in CLASSES:
        print(
            f"{sentiment}: {len(eligible[sentiment])}"
        )

    selected = sample_reviews(eligible)

    df = pd.DataFrame(selected)

    # Remove internal hash before saving.
    df = df.drop(columns=["review_hash"])

    # Annotation columns.
    df["evidence"] = ""
    df["aspect"] = ""
    df["opinion"] = ""
    df["human_sentiment"] = ""

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 55)
    print("SAMPLING COMPLETED")
    print("=" * 55)

    print(f"Total sampled reviews: {len(df)}")
    print(f"Random seed: {RANDOM_SEED}")
    print(f"Output: {OUTPUT_FILE}")

    print("\nSource review distribution:")

    print(
        df["source_label"]
        .value_counts()
        .to_string()
    )

    print("\nThe original dataset was not modified.")


if __name__ == "__main__":
    main()
