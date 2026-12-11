
from transformers import pipeline
import torch

EXTRACTION_MODEL = "yangheng/deberta-v3-base-end2end-absa"
SENTIMENT_MODEL = "yangheng/deberta-v3-base-absa-v1.1"

device = 0 if torch.cuda.is_available() else -1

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

print("\nBoth models loaded successfully!")

reviews = [
    "I loved the suspense and cinematography, but the action sequences were too long.",
    "The acting was phenomenal, but the screenplay was weak and predictable.",
    "The visuals were stunning, although the background music was disappointing."
]

for index, review in enumerate(reviews, start=1):

    print("\n" + "=" * 75)
    print(f"REVIEW {index}: {review}")
    print("-" * 75)

    extracted_aspects = extractor(review)

    if not extracted_aspects:
        print("No aspects detected.")
        continue

    seen_aspects = set()

    for item in extracted_aspects:

        aspect = item["word"].strip()

        if not aspect or aspect.lower() in seen_aspects:
            continue

        seen_aspects.add(aspect.lower())

        sentiment = classifier(
            review,
            text_pair=aspect
        )[0]

        print(
            f"Aspect: {aspect} | "
            f"Sentiment: {sentiment['label']} | "
            f"Confidence: {sentiment['score']:.4f}"
        )
