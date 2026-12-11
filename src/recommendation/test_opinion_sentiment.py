
from transformers import pipeline

MODEL_NAME = "yangheng/deberta-v3-base-absa-v1.1"

print("\nCINEMIND - OPINION SENTIMENT TEST")
print("=" * 80)

print("\nLoading ABSA sentiment model...")

classifier = pipeline(
    "text-classification",
    model=MODEL_NAME
)

print("Model loaded successfully!")

test_cases = [
    ("The action sequences were exciting.", "action sequences"),
    ("The action sequences were unnecessarily long.", "action sequences"),
    ("The cinematography was beautiful.", "cinematography"),
    ("The lighting was too dark.", "lighting"),
    ("The acting was phenomenal.", "acting"),
    ("The character development was weak.", "character development"),
    ("The soundtrack was excellent.", "soundtrack"),
    ("Some sound effects were irritating.", "sound effects"),
    ("The screenplay was predictable.", "screenplay")
]

for index, (review, aspect) in enumerate(test_cases, start=1):

    result = classifier(
        review,
        text_pair=aspect
    )[0]

    print(f"\nTEST {index}")
    print("-" * 80)
    print(f"Review: {review}")
    print(f"Aspect: {aspect}")
    print(f"Predicted sentiment: {result['label']}")
    print(f"Confidence: {result['score']:.4f}")

print("\nOPINION SENTIMENT TEST COMPLETED")
print("No preference profile was modified.")
