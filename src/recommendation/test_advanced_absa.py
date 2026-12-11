
from transformers import pipeline
import torch

MODEL_NAME = "yangheng/deberta-v3-base-end2end-absa"

print("Loading advanced ABSA model...")
print("This may take a few minutes on the first run.")

device = 0 if torch.cuda.is_available() else -1

absa_pipeline = pipeline(
    "token-classification",
    model=MODEL_NAME,
    aggregation_strategy="simple",
    device=device
)

print("\nModel loaded successfully!")


reviews = [
    "I loved the suspense and cinematography, but the action sequences were too long.",
    "The acting was phenomenal, but the screenplay was weak and predictable.",
    "The visuals were stunning, although the background music was disappointing.",
    "The action was exciting but unnecessarily lengthy and repetitive.",
    "I did not enjoy the story, but the performances and direction were excellent.",
    "The movie was visually beautiful, emotionally engaging, and had an outstanding soundtrack.",
    "The plot was not bad, but the characters were poorly developed."
]

for index, review in enumerate(reviews, start=1):
    print("\n" + "=" * 70)
    print(f"REVIEW {index}: {review}")
    print("-" * 70)

    results = absa_pipeline(review)

    if not results:
        print("No aspects detected.")
        continue

    for result in results:
        print(
            f"Aspect: {result['word']} | "
            f"Sentiment: {result['entity_group']} | "
            f"Confidence: {result['score']:.4f}"
        )
