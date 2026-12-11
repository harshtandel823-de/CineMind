
from transformers import pipeline
import torch

MODEL = "yangheng/deberta-v3-base-end2end-absa"

device = 0 if torch.cuda.is_available() else -1

print("Loading ABSA extraction model...")

extractor = pipeline(
    "token-classification",
    model=MODEL,
    aggregation_strategy="simple",
    device=device
)

reviews = [
    "The action sequences were exciting, but unnecessarily long.",

    "The cinematography was beautiful, but the lighting was too dark.",

    "The acting was phenomenal, although the character development was weak.",

    "The soundtrack was excellent, but some sound effects were irritating.",

    "The suspense was brilliant, but the predictable screenplay ruined the experience."
]

for index, review in enumerate(reviews, start=1):

    print("\n" + "=" * 75)
    print(f"REVIEW {index}: {review}")
    print("-" * 75)

    results = extractor(review)

    if not results:
        print("No aspects extracted.")
        continue

    for item in results:
        print(
            f"Extracted phrase: {item['word']} | "
            f"Confidence: {item['score']:.4f}"
        )
