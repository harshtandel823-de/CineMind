
from transformers import pipeline

print("\nCINEMIND - MATCHED ASPECT EVIDENCE EXPERIMENT")
print("=" * 85)

classifier = pipeline(
    "text-classification",
    model="yangheng/deberta-v3-base-absa-v1.1"
)

test_cases = [
    {
        "aspect": "plot",
        "evidence": [
            "The plot was predictable",
            "The plot felt predictable",
            "The plot was too predictable",
            "The plot was surprisingly predictable",
            "The plot was predictable and boring"
        ]
    },
    {
        "aspect": "screenplay",
        "evidence": [
            "The screenplay was predictable",
            "The screenplay felt predictable",
            "The screenplay was too predictable",
            "The screenplay was surprisingly predictable",
            "The screenplay was predictable and boring"
        ]
    }
]

for case in test_cases:

    aspect = case["aspect"]

    print("\n" + "#" * 85)
    print("ASPECT:", aspect.upper())
    print("#" * 85)

    for evidence in case["evidence"]:

        predictions = classifier(
            evidence,
            text_pair=aspect,
            top_k=None
        )

        if (
            isinstance(predictions, list)
            and len(predictions) == 1
            and isinstance(predictions[0], list)
        ):
            predictions = predictions[0]

        predictions = sorted(
            predictions,
            key=lambda item: item["score"],
            reverse=True
        )

        print("\nEvidence:", evidence)

        for prediction in predictions:
            print(
                f"  {prediction['label']:<12}"
                f"{prediction['score']:.4f}"
            )

print("\n" + "=" * 85)
print("MATCHED ASPECT EXPERIMENT COMPLETED")
