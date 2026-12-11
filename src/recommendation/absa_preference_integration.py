
from transformers import pipeline
import torch

from specific_preference_profile import (
    load_extended_profile,
    add_specific_preference,
    display_extended_profile
)

EXTRACTION_MODEL = "yangheng/deberta-v3-base-end2end-absa"
SENTIMENT_MODEL = "yangheng/deberta-v3-base-absa-v1.1"

USER_ID = "test_user_001"

# Confidence threshold for accepting predictions.
CONFIDENCE_THRESHOLD = 0.80

device = 0 if torch.cuda.is_available() else -1


def load_absa_models():
    print("Loading aspect extraction model...")

    extractor = pipeline(
        "token-classification",
        model=EXTRACTION_MODEL,
        aggregation_strategy="simple",
        device=device
    )

    print("Loading aspect sentiment model...")

    classifier = pipeline(
        "text-classification",
        model=SENTIMENT_MODEL,
        device=device
    )

    print("Both models loaded successfully!")

    return extractor, classifier


def map_sentiment(label):
    """Convert model labels into profile sentiment labels."""

    label = label.strip().lower()

    if label in ("positive", "negative", "neutral"):
        return label

    if label == "label_0":
        return "negative"

    if label == "label_1":
        return "neutral"

    if label == "label_2":
        return "positive"

    raise ValueError(f"Unknown sentiment label: {label}")


def extract_review_preferences(review, extractor, classifier, profile):
    print("\nReview:", review)
    print("-" * 75)

    extracted_aspects = extractor(review)

    if not extracted_aspects:
        print("No aspects detected.")
        return

    seen_aspects = set()

    for item in extracted_aspects:

        aspect = item["word"].strip()

        if not aspect:
            continue

        key = aspect.lower()

        if key in seen_aspects:
            continue

        seen_aspects.add(key)

        # Classify sentiment for the extracted aspect.
        result = classifier(
            review,
            text_pair=aspect
        )[0]

        confidence = result["score"]
        sentiment = map_sentiment(result["label"])

        if confidence < CONFIDENCE_THRESHOLD:
            print(
                f"Skipped: {aspect} | "
                f"Low confidence: {confidence:.4f}"
            )
            continue

        # Store exact aspect separately from its broad category.
        # The current taxonomy is used only to identify the category.
        from aspect_taxonomy_v2 import normalize_aspect

        normalized = normalize_aspect(aspect)

        category = normalized["category"]

        if not category:
            category = normalized["normalized_aspect"]

        add_specific_preference(
            profile,
            category,
            aspect,
            sentiment
        )

        print(
            f"Aspect: {aspect} | "
            f"Category: {category} | "
            f"Sentiment: {sentiment} | "
            f"Confidence: {confidence:.4f}"
        )


def main():

    print("\nCINEMIND - ABSA PREFERENCE INTEGRATION")
    print("=" * 75)

    # Load models once.
    extractor, classifier = load_absa_models()

    # Load profile into memory.
    profile = load_extended_profile(USER_ID)

    print("\nExisting profile loaded.")
    print(
        "Legacy preferences:",
        len(profile.get("legacy_preferences", {}))
    )

    # Synthetic sample reviews for testing.
    reviews = [
        "I loved the suspense and cinematography, "
        "but the action sequences were too long.",

        "The acting was phenomenal, "
        "but the screenplay was weak and predictable.",

        "The visuals were stunning, "
        "although the background music was disappointing."
    ]

    for review in reviews:
        extract_review_preferences(
            review,
            extractor,
            classifier,
            profile
        )

    print("\n" + "=" * 75)
    print("UPDATED IN-MEMORY PREFERENCE PROFILE")

    display_extended_profile(profile)

    print("\nTEST COMPLETED.")
    print("No profile was saved or modified.")


if __name__ == "__main__":
    main()
