

from transformers import pipeline

MODEL_NAME = "yangheng/deberta-v3-base-absa-v1.1"

print("Loading aspect-conditioned sentiment model...")

classifier = pipeline(
    "text-classification",
    model=MODEL_NAME
)

print("Model loaded successfully!")

test_cases = [
    {
        "review": "The action was exciting but unnecessarily lengthy.",
        "aspect": "action",
        "expected": "Mixed / uncertain"
    },
    {
        "review": "The suspense was excellent, but the cinematography was dull.",
        "aspect": "suspense",
        "expected": "Positive"
    },
    {
        "review": "The suspense was excellent, but the cinematography was dull.",
        "aspect": "cinematography",
        "expected": "Negative"
    },
    {
        "review": "The story was not bad, but the acting was terrible.",
        "aspect": "story",
        "expected": "Positive or Neutral"
    },
    {
        "review": "The story was not bad, but the acting was terrible.",
        "aspect": "acting",
        "expected": "Negative"
    },
    {
        "review": "The visuals were stunning, although the music was disappointing.",
        "aspect": "visuals",
        "expected": "Positive"
    },
    {
        "review": "The visuals were stunning, although the music was disappointing.",
        "aspect": "music",
        "expected": "Negative"
    },
    {
        "review": "The movie had brilliant performances but a predictable plot.",
        "aspect": "performances",
        "expected": "Positive"
    },
    {
        "review": "The movie had brilliant performances but a predictable plot.",
        "aspect": "plot",
        "expected": "Negative"
    }
]

for i, test in enumerate(test_cases, start=1):
    result = classifier(
        test["review"],
        text_pair=test["aspect"]
    )[0]

    print("\n" + "=" * 70)
    print(f"TEST {i}")
    print("Review:", test["review"])
    print("Aspect:", test["aspect"])
    print("Expected:", test["expected"])
    print("Predicted:", result["label"])
    print(f"Confidence: {result['score']:.4f}")
