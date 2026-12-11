
from transformers import pipeline

print("\nCINEMIND - ABSA CONTEXT EXPERIMENT")
print("=" * 80)

classifier = pipeline(
    "text-classification",
    model="yangheng/deberta-v3-base-absa-v1.1"
)

test_cases = [
    {
        "aspect": "screenplay",
        "inputs": [
            "predictable",
            "predictable screenplay",
            "The predictable screenplay ruined the experience."
        ]
    },
    {
        "aspect": "sound effects",
        "inputs": [
            "irritating",
            "irritating sound effects",
            "Some sound effects were irritating."
        ]
    }
]

for case in test_cases:

    print("\n" + "=" * 80)
    print("ASPECT:", case["aspect"])
    print("=" * 80)

    for text in case["inputs"]:

        result = classifier(
            text,
            text_pair=case["aspect"]
        )[0]

        print("\nInput:", text)
        print("Prediction:", result["label"])
        print("Confidence:", round(result["score"], 4))

print("\nEXPERIMENT COMPLETED")
