
import pandas as pd
from transformers import pipeline

MODEL_NAME = "yangheng/deberta-v3-base-absa-v1.1"

print("\nCINEMIND - THREE-WAY ABSA INPUT COMPARISON")
print("=" * 75)

classifier = pipeline(
    "text-classification",
    model=MODEL_NAME,
    tokenizer=MODEL_NAME
)

# Same diagnostic cases used in the previous experiment.
TEST_CASES = [
    {
        "id": 1,
        "aspect": "plot",
        "opinion": "predictable",
        "evidence": "The plot was predictable.",
        "focused": "The plot was predictable."
    },
    {
        "id": 2,
        "aspect": "plot",
        "opinion": "predictable",
        "evidence": "The plot felt predictable.",
        "focused": "The plot felt predictable."
    },
    {
        "id": 3,
        "aspect": "plot",
        "opinion": "too predictable",
        "evidence": "The plot was too predictable.",
        "focused": "The plot was too predictable."
    },
    {
        "id": 4,
        "aspect": "plot",
        "opinion": "predictable",
        "evidence": "Unfortunately, the plot was predictable.",
        "focused": "Unfortunately, the plot was predictable."
    },
    {
        "id": 5,
        "aspect": "plot",
        "opinion": "predictable and disappointing",
        "evidence": "The plot was predictable and disappointing.",
        "focused": "The plot was predictable and disappointing."
    },
    {
        "id": 6,
        "aspect": "acting",
        "opinion": "excellent",
        "evidence": "The acting was excellent.",
        "focused": "The acting was excellent."
    },
    {
        "id": 7,
        "aspect": "cinematography",
        "opinion": "dull",
        "evidence": "The cinematography was dull.",
        "focused": "The cinematography was dull."
    },
    {
        "id": 8,
        "aspect": "action sequences",
        "opinion": "exciting",
        "evidence": (
            "The action sequences were exciting "
            "but unnecessarily long."
        ),
        "focused": "The action sequences were exciting."
    },
    {
        "id": 9,
        "aspect": "action sequences",
        "opinion": "unnecessarily long",
        "evidence": (
            "The action sequences were exciting "
            "but unnecessarily long."
        ),
        "focused": "The action sequences were unnecessarily long."
    }
]


def predict_sentiment(text, aspect):
    result = classifier(
        text,
        text_pair=aspect
    )[0]

    return {
        "sentiment": result["label"].capitalize(),
        "confidence": round(float(result["score"]), 4)
    }


results = []

for case in TEST_CASES:
    aspect = case["aspect"]

    # Strategy A: Full evidence + aspect
    full = predict_sentiment(
        case["evidence"],
        aspect
    )

    # Strategy B: Opinion only + aspect
    opinion = predict_sentiment(
        case["opinion"],
        aspect
    )

    # Strategy C: Focused evidence + aspect
    focused = predict_sentiment(
        case["focused"],
        aspect
    )

    print("\n" + "-" * 75)
    print(f"TEST {case['id']}: {aspect}")
    print(f"Original: {case['evidence']}")
    print(f"Opinion: {case['opinion']}")
    print(f"Focused: {case['focused']}")

    print(
        f"Full evidence : {full['sentiment']} "
        f"({full['confidence']})"
    )
    print(
        f"Opinion only  : {opinion['sentiment']} "
        f"({opinion['confidence']})"
    )
    print(
        f"Focused       : {focused['sentiment']} "
        f"({focused['confidence']})"
    )

    results.append({
        "test_id": case["id"],
        "aspect": aspect,
        "opinion": case["opinion"],
        "original_evidence": case["evidence"],
        "focused_evidence": case["focused"],

        "full_evidence_prediction": full["sentiment"],
        "full_evidence_confidence": full["confidence"],

        "opinion_only_prediction": opinion["sentiment"],
        "opinion_only_confidence": opinion["confidence"],

        "focused_prediction": focused["sentiment"],
        "focused_confidence": focused["confidence"]
    })


df = pd.DataFrame(results)

output_path = (
    "data/evaluation/absa_three_strategy_comparison.csv"
)

df.to_csv(output_path, index=False)

print("\n" + "=" * 75)
print("THREE-WAY STRATEGY SUMMARY")
print("=" * 75)

for column in [
    "full_evidence_prediction",
    "opinion_only_prediction",
    "focused_prediction"
]:
    print(f"\n{column}:")
    print(df[column].value_counts())

print("\nPairwise agreement:")

print(
    "Full vs Opinion:",
    (df["full_evidence_prediction"] ==
     df["opinion_only_prediction"]).sum(),
    "/ 9"
)

print(
    "Full vs Focused:",
    (df["full_evidence_prediction"] ==
     df["focused_prediction"]).sum(),
    "/ 9"
)

print(
    "Opinion vs Focused:",
    (df["opinion_only_prediction"] ==
     df["focused_prediction"]).sum(),
    "/ 9"
)

print(f"\nSaved results to: {output_path}")
print("No production pipeline or preference profile was modified.")
