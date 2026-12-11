
import re
import torch
from transformers import pipeline

EXTRACTION_MODEL = "yangheng/deberta-v3-base-end2end-absa"
SENTIMENT_MODEL = "yangheng/deberta-v3-base-absa-v1.1"

device = 0 if torch.cuda.is_available() else -1

CONFIDENCE_THRESHOLD = 0.40


def split_into_clauses(review):

    pattern = r"\b(?:but|although|however|whereas|yet)\b"

    return [
        clause.strip(" ,.")
        for clause in re.split(
            pattern,
            review,
            flags=re.IGNORECASE
        )
        if clause.strip(" ,.")
    ]


def map_sentiment(label):

    label = label.lower()

    if label in ("positive", "negative", "neutral"):
        return label

    if label == "label_0":
        return "negative"

    if label == "label_1":
        return "neutral"

    if label == "label_2":
        return "positive"

    return "unknown"


def main():

    print("\nCINEMIND - CLAUSE LEVEL ABSA")
    print("=" * 75)

    print("\nLoading extraction model...")

    extractor = pipeline(
        "token-classification",
        model=EXTRACTION_MODEL,
        aggregation_strategy="simple",
        device=device
    )

    print("\nLoading sentiment model...")

    classifier = pipeline(
        "text-classification",
        model=SENTIMENT_MODEL,
        device=device
    )

    print("\nBoth models loaded successfully!")

    reviews = [
        "The action sequences were exciting, but unnecessarily long.",

        "The cinematography was beautiful, but the lighting was too dark.",

        "The acting was phenomenal, although the character development was weak.",

        "The soundtrack was excellent, but some sound effects were irritating.",

        "The suspense was brilliant, but the predictable screenplay ruined the experience."
    ]

    for review_index, review in enumerate(reviews, start=1):

        print("\n" + "=" * 75)
        print(f"REVIEW {review_index}: {review}")
        print("=" * 75)

        clauses = split_into_clauses(review)

        previous_aspects = []

        for clause_index, clause in enumerate(clauses, start=1):

            print(f"\nCLAUSE {clause_index}: {clause}")

            extracted = extractor(clause)

            current_aspects = []

            for item in extracted:

                aspect = item["word"].strip()

                if not aspect:
                    continue

                if aspect.lower() not in [
                    a.lower() for a in current_aspects
                ]:
                    current_aspects.append(aspect)

            inherited = False

            # Experimental fallback:
            # If a contrastive clause has no explicit aspect,
            # associate it with the immediately preceding aspect.
            if not current_aspects and clause_index > 1:
                if previous_aspects:
                    current_aspects = previous_aspects.copy()
                    inherited = True

            if not current_aspects:
                print("No aspect detected or inherited.")
                previous_aspects = []
                continue

            for aspect in current_aspects:

                result = classifier(
                    clause,
                    text_pair=aspect
                )[0]

                sentiment = map_sentiment(result["label"])
                confidence = result["score"]

                print(
                    f"Aspect: {aspect} | "
                    f"Sentiment: {sentiment} | "
                    f"Confidence: {confidence:.4f} | "
                    f"Inherited: {inherited}"
                )

                if confidence < CONFIDENCE_THRESHOLD:
                    print("WARNING: Low sentiment confidence.")

            # Only explicit aspects become the next clause's context.
            previous_aspects = current_aspects if not inherited else previous_aspects

    print("\n" + "=" * 75)
    print("CLAUSE-LEVEL ABSA TEST COMPLETED")
    print("No profile was saved or modified.")


if __name__ == "__main__":
    main()
