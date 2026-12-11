
import os
import pandas as pd
from transformers import pipeline

MODEL_NAME = "yangheng/deberta-v3-base-absa-v1.1"

print("\nCINEMIND - ABSA INPUT STRATEGY COMPARISON")
print("=" * 75)

classifier = pipeline(
    "text-classification",
    model=MODEL_NAME
)

# Each example contains a manually specified aspect,
# opinion and evidence span. No extraction is performed here.

test_cases = [
    {
        "id": 1,
        "aspect": "plot",
        "opinion": "predictable",
        "evidence": "The plot was predictable."
    },
    {
        "id": 2,
        "aspect": "plot",
        "opinion": "predictable",
        "evidence": "The plot felt predictable."
    },
    {
        "id": 3,
        "aspect": "plot",
        "opinion": "too predictable",
        "evidence": "The plot was too predictable."
    },
    {
        "id": 4,
        "aspect": "plot",
        "opinion": "predictable",
        "evidence": "Unfortunately, the plot was predictable."
    },
    {
        "id": 5,
        "aspect": "plot",
        "opinion": "predictable and disappointing",
        "evidence": "The plot was predictable and disappointing."
    },
    {
        "id": 6,
        "aspect": "acting",
        "opinion": "excellent",
        "evidence": "The acting was excellent."
    },
    {
        "id": 7,
        "aspect": "cinematography",
        "opinion": "dull",
        "evidence": "The cinematography was dull."
    },
    {
        "id": 8,
        "aspect": "action sequences",
        "opinion": "exciting",
        "evidence": "The action sequences were exciting but unnecessarily long."
    },
    {
        "id": 9,
        "aspect": "action sequences",
        "opinion": "unnecessarily long",
        "evidence": "The action sequences were exciting but unnecessarily long."
    },
]

results = []

for case in test_cases:

    # Strategy A: Full evidence + aspect
    full_result = classifier(
        case["evidence"],
        text_pair=case["aspect"]
    )[0]

    # Strategy B: Opinion phrase + aspect
    opinion_result = classifier(
        case["opinion"],
        text_pair=case["aspect"]
    )[0]

    results.append({
        "test_id": case["id"],
        "aspect": case["aspect"],
        "opinion": case["opinion"],
        "evidence": case["evidence"],

        "full_evidence_prediction": full_result["label"],
        "full_evidence_confidence": full_result["score"],

        "opinion_only_prediction": opinion_result["label"],
        "opinion_only_confidence": opinion_result["score"],

        "predictions_agree": (
            full_result["label"] == opinion_result["label"]
        )
    })

    print("\n" + "-" * 75)
    print("TEST:", case["id"])
    print("Aspect:", case["aspect"])
    print("Opinion:", case["opinion"])

    print(
        "Full evidence:",
        full_result["label"],
        f"({full_result['score']:.4f})"
    )

    print(
        "Opinion only:",
        opinion_result["label"],
        f"({opinion_result['score']:.4f})"
    )

    print(
        "Predictions agree:",
        full_result["label"] == opinion_result["label"]
    )


# Save results
os.makedirs("data/evaluation", exist_ok=True)

df = pd.DataFrame(results)

output_path = (
    "data/evaluation/absa_input_strategy_comparison.csv"
)

df.to_csv(output_path, index=False)

print("\n" + "=" * 75)
print("INPUT STRATEGY SUMMARY")
print("=" * 75)

print(
    "Agreement:",
    f"{df['predictions_agree'].sum()}/{len(df)}"
)

print("\nFull evidence predictions:")
print(df["full_evidence_prediction"].value_counts())

print("\nOpinion-only predictions:")
print(df["opinion_only_prediction"].value_counts())

print("\nSaved:", output_path)
print("No preference profile was modified.")
