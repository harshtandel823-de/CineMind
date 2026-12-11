
import os
import pandas as pd
import torch

from transformers import pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

MODEL_NAME = "yangheng/deberta-v3-base-absa-v1.1"

INPUT_FILE = "data/evaluation/absa_annotation_pilot.csv"

OUTPUT_FILE = "data/evaluation/absa_pilot_predictions.csv"

LABELS = ["Positive", "Negative", "Neutral"]


# --------------------------------------------------
# 2. LOAD ANNOTATION DATA
# --------------------------------------------------

print("\nLoading annotation dataset...")

df = pd.read_csv(INPUT_FILE)

required_columns = [
    "evidence",
    "aspect",
    "human_sentiment"
]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Missing required column: {column}")

if df[required_columns].isnull().any().any():
    raise ValueError(
        "Missing evidence, aspect, or human sentiment values."
    )

if not df["human_sentiment"].isin(LABELS).all():
    raise ValueError("Invalid human sentiment labels found.")

print(f"Loaded {len(df)} annotations.")


# --------------------------------------------------
# 3. LOAD DEBERTA ABSA MODEL
# --------------------------------------------------

print("\nLoading DeBERTa ABSA model...")

device = 0 if torch.cuda.is_available() else -1

classifier = pipeline(
    "text-classification",
    model=MODEL_NAME,
    tokenizer=MODEL_NAME,
    device=device
)

print("Model loaded successfully.")


# --------------------------------------------------
# 4. PREDICT SENTIMENT
# --------------------------------------------------

def get_predictions(result):
    """
    Normalize Transformers pipeline output.
    """

    if isinstance(result, list) and result:
        if isinstance(result[0], list):
            result = result[0]

    return result


predicted_sentiments = []
confidence_scores = []

print("\nRunning predictions...\n")

for index, row in df.iterrows():

    evidence = str(row["evidence"])
    aspect = str(row["aspect"])

    result = classifier(
        evidence,
        text_pair=aspect,
        top_k=None
    )

    predictions = get_predictions(result)

    best_prediction = max(
        predictions,
        key=lambda item: item["score"]
    )

    sentiment = best_prediction["label"].strip().capitalize()
    confidence = float(best_prediction["score"])

    predicted_sentiments.append(sentiment)
    confidence_scores.append(confidence)

    print(f"Example {index + 1}")
    print(f"Aspect: {aspect}")
    print(f"Human: {row['human_sentiment']}")
    print(f"Predicted: {sentiment}")
    print(f"Confidence: {confidence:.4f}")
    print("-" * 45)


# --------------------------------------------------
# 5. SAVE PREDICTIONS
# --------------------------------------------------

df["predicted_sentiment"] = predicted_sentiments
df["confidence"] = confidence_scores

df.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)

print(f"\nPredictions saved to: {OUTPUT_FILE}")


# --------------------------------------------------
# 6. EVALUATION METRICS
# --------------------------------------------------

y_true = df["human_sentiment"]
y_pred = df["predicted_sentiment"]

accuracy = accuracy_score(y_true, y_pred)

macro_f1 = f1_score(
    y_true,
    y_pred,
    labels=LABELS,
    average="macro",
    zero_division=0
)

print("\n" + "=" * 55)
print("ABSA PILOT EVALUATION RESULTS")
print("=" * 55)

print(f"\nTotal examples: {len(df)}")
print(f"Accuracy: {accuracy:.4f}")
print(f"Macro F1-score: {macro_f1:.4f}")

print("\nClassification Report:")

print(
    classification_report(
        y_true,
        y_pred,
        labels=LABELS,
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print("Label order:", LABELS)

print(
    confusion_matrix(
        y_true,
        y_pred,
        labels=LABELS
    )
)

print("\nEvaluation completed.")
