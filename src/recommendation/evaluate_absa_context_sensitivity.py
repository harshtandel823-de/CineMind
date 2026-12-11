
import pandas as pd
from transformers import pipeline


# ---------------------------------------------------------
# 1. LOAD MODEL
# ---------------------------------------------------------

MODEL_NAME = "yangheng/deberta-v3-base-absa-v1.1"

print("\nCINEMIND - ABSA CONTEXT SENSITIVITY EXPERIMENT")
print("=" * 75)

classifier = pipeline(
    "text-classification",
    model=MODEL_NAME
)

print("Model loaded successfully!")


# ---------------------------------------------------------
# 2. CONTROLLED TEST CASES
# ---------------------------------------------------------

test_cases = [

    # Same aspect, different contexts, predictable
    {
        "group": "predictable_context",
        "aspect": "plot",
        "evidence": "The plot was predictable."
    },
    {
        "group": "predictable_context",
        "aspect": "plot",
        "evidence": "The plot felt predictable."
    },
    {
        "group": "predictable_context",
        "aspect": "plot",
        "evidence": "The plot was too predictable."
    },
    {
        "group": "predictable_context",
        "aspect": "plot",
        "evidence": "Unfortunately, the plot was predictable."
    },
    {
        "group": "predictable_context",
        "aspect": "plot",
        "evidence": "The plot was predictable and disappointing."
    },

    # Same aspect, different contexts, positive
    {
        "group": "positive_context",
        "aspect": "acting",
        "evidence": "The acting was excellent."
    },
    {
        "group": "positive_context",
        "aspect": "acting",
        "evidence": "The acting felt excellent."
    },
    {
        "group": "positive_context",
        "aspect": "acting",
        "evidence": "The acting was genuinely excellent."
    },
    {
        "group": "positive_context",
        "aspect": "acting",
        "evidence": "Fortunately, the acting was excellent."
    },

    # Same aspect, different contexts, negative
    {
        "group": "negative_context",
        "aspect": "cinematography",
        "evidence": "The cinematography was dull."
    },
    {
        "group": "negative_context",
        "aspect": "cinematography",
        "evidence": "The cinematography felt dull."
    },
    {
        "group": "negative_context",
        "aspect": "cinematography",
        "evidence": "The cinematography was extremely dull."
    },
    {
        "group": "negative_context",
        "aspect": "cinematography",
        "evidence": "Unfortunately, the cinematography was dull."
    },

    # Mixed sentiment: aspect-specific contrast
    {
        "group": "mixed_sentiment",
        "aspect": "action sequences",
        "evidence": "The action sequences were exciting."
    },
    {
        "group": "mixed_sentiment",
        "aspect": "action sequences",
        "evidence": "The action sequences were unnecessarily long."
    },
    {
        "group": "mixed_sentiment",
        "aspect": "action sequences",
        "evidence": "The action sequences were exciting but unnecessarily long."
    },
]


# ---------------------------------------------------------
# 3. RUN CLASSIFIER
# ---------------------------------------------------------

results = []

for index, case in enumerate(test_cases, start=1):

    prediction = classifier(
        case["evidence"],
        text_pair=case["aspect"]
    )[0]

    result = {
        "test_id": index,
        "group": case["group"],
        "aspect": case["aspect"],
        "evidence": case["evidence"],
        "predicted_sentiment": prediction["label"],
        "confidence": prediction["score"]
    }

    results.append(result)

    print("\n" + "-" * 75)
    print(f"TEST {index}")
    print("Group:", case["group"])
    print("Aspect:", case["aspect"])
    print("Evidence:", case["evidence"])
    print("Prediction:", prediction["label"])
    print("Confidence:", f"{prediction['score']:.4f}")


# ---------------------------------------------------------
# 4. SAVE RESULTS
# ---------------------------------------------------------

df = pd.DataFrame(results)

output_path = (
    "data/evaluation/absa_context_sensitivity_results.csv"
)

import os
os.makedirs("data/evaluation", exist_ok=True)

df.to_csv(output_path, index=False)


# ---------------------------------------------------------
# 5. MEASURE PREDICTION STABILITY
# ---------------------------------------------------------

print("\n" + "=" * 75)
print("CONTEXT SENSITIVITY SUMMARY")
print("=" * 75)

for group, group_df in df.groupby("group"):

    predictions = group_df["predicted_sentiment"].tolist()
    unique_predictions = set(predictions)

    print(f"\nGroup: {group}")
    print("Number of tests:", len(group_df))
    print("Unique predictions:", unique_predictions)
    print("Prediction changes:", len(unique_predictions) > 1)

    print(
        "Confidence range:",
        f"{group_df['confidence'].min():.4f}",
        "to",
        f"{group_df['confidence'].max():.4f}"
    )


print("\nResults saved to:", output_path)
print("No preference profile was modified.")
print("=" * 75)
