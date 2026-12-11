
"""
CineMind ABSA - Sentiment Classification Pilot Evaluator

Evaluates DeBERTa sentiment classification using reviewed evidence
and aspect pairs from the Gold Annotation workbook.

This evaluates sentiment classification only.
It does NOT evaluate spaCy aspect/opinion extraction.
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from transformers import pipeline


MODEL_NAME = "yangheng/deberta-v3-base-absa-v1.1"


def normalize_label(label):
    """Convert model labels into Positive, Negative or Neutral."""

    value = str(label).strip().lower()
    value = value.replace("label_", "")

    aliases = {
        "positive": "Positive",
        "negative": "Negative",
        "neutral": "Neutral",
        "pos": "Positive",
        "neg": "Negative",
        "neu": "Neutral",
    }

    if value not in aliases:
        raise ValueError(
            f"Unknown model label: {label}. "
            "Inspect the model's label mapping."
        )

    return aliases[value]


def load_gold_rows(workbook_path):

    workbook = load_workbook(workbook_path, data_only=True)

    if "Gold Annotation" not in workbook.sheetnames:
        raise ValueError(
            "Workbook does not contain Gold Annotation sheet."
        )

    sheet = workbook["Gold Annotation"]

    headers = [
        cell.value for cell in sheet[1]
    ]

    required_columns = [
        "gold_pair_id",
        "candidate_id",
        "evidence_sentence_verified",
        "aspect",
        "human_final_sentiment",
        "include_in_gold",
    ]

    for column in required_columns:
        if column not in headers:
            raise ValueError(
                f"Missing required column: {column}"
            )

    records = []

    for values in sheet.iter_rows(
        min_row=2,
        values_only=True
    ):

        row = dict(zip(headers, values))

        include = str(
            row.get("include_in_gold") or ""
        ).strip().lower()

        sentiment = str(
            row.get("human_final_sentiment") or ""
        ).strip().capitalize()

        evidence = str(
            row.get("evidence_sentence_verified") or ""
        ).strip()

        aspect = str(
            row.get("aspect") or ""
        ).strip()

        # Only explicitly included and labelled rows
        # are used for evaluation.

        if (
            include.startswith("yes")
            and sentiment in [
                "Positive",
                "Negative",
                "Neutral",
            ]
            and evidence
            and aspect
        ):

            records.append({
                "gold_pair_id": row.get("gold_pair_id"),
                "candidate_id": row.get("candidate_id"),
                "aspect": aspect,
                "evidence": evidence,
                "gold_sentiment": sentiment,
            })

    dataframe = pd.DataFrame(records)

    if dataframe.empty:
        raise ValueError(
            "No labelled gold examples found. "
            "Check include_in_gold and human_final_sentiment "
            "in the Gold Annotation sheet."
        )

    return dataframe


def main():

    parser = argparse.ArgumentParser(
        description="CineMind ABSA sentiment evaluator"
    )

    parser.add_argument(
        "--workbook",
        required=True,
        help="Path to the gold annotation workbook",
    )

    parser.add_argument(
        "--output-dir",
        default="data/evaluation/absa_pilot_results",
    )

    parser.add_argument(
        "--device",
        type=int,
        default=-1,
        help="-1 for CPU, 0 for first CUDA GPU",
    )

    args = parser.parse_args()

    workbook_path = Path(args.workbook)

    if not workbook_path.exists():
        raise FileNotFoundError(
            f"Workbook not found: {workbook_path}"
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # STEP 1: LOAD GOLD ANNOTATIONS

    gold = load_gold_rows(workbook_path)

    print("\nGOLD DATASET LOADED")
    print("=" * 60)

    print("Total labelled examples:", len(gold))

    print("\nGold sentiment distribution:")
    print(
        gold["gold_sentiment"].value_counts().to_string()
    )

    # STEP 2: LOAD DEBERTA MODEL

    print("\nLoading ABSA model...")
    print(MODEL_NAME)

    classifier = pipeline(
        "text-classification",
        model=MODEL_NAME,
        device=args.device,
    )

    print("Model loaded successfully!")

    # STEP 3: RUN SENTIMENT PREDICTIONS

    predictions = []

    print("\nRUNNING SENTIMENT EVALUATION")
    print("=" * 60)

    for index, row in gold.iterrows():

        result = classifier(
            row["evidence"],
            text_pair=row["aspect"],
        )[0]

        predicted_sentiment = normalize_label(
            result["label"]
        )

        confidence = float(result["score"])

        predictions.append({
            **row.to_dict(),
            "predicted_sentiment": predicted_sentiment,
            "confidence": confidence,
            "raw_model_label": result["label"],
        })

        print(
            f"[{len(predictions)}/{len(gold)}] "
            f"{row['candidate_id']} | "
            f"Gold: {row['gold_sentiment']} | "
            f"Predicted: {predicted_sentiment} | "
            f"Confidence: {confidence:.4f}"
        )

    results = pd.DataFrame(predictions)

    # STEP 4: SAVE PREDICTIONS

    predictions_path = (
        output_dir / "absa_sentiment_pilot_predictions.csv"
    )

    results.to_csv(
        predictions_path,
        index=False,
        encoding="utf-8-sig",
    )

    # STEP 5: CALCULATE METRICS

    y_true = results["gold_sentiment"]
    y_pred = results["predicted_sentiment"]

    all_labels = [
        "Positive",
        "Negative",
        "Neutral",
    ]

    accuracy = accuracy_score(
        y_true,
        y_pred,
    )

    macro_f1_all_classes = f1_score(
        y_true,
        y_pred,
        labels=all_labels,
        average="macro",
        zero_division=0,
    )

    macro_f1_present_classes = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=all_labels,
        output_dict=True,
        zero_division=0,
    )

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=all_labels,
    )

    metrics = {
        "evaluation_type": "Sentiment classification only",
        "model": MODEL_NAME,
        "number_of_examples": int(len(results)),
        "gold_distribution": (
            results["gold_sentiment"]
            .value_counts()
            .to_dict()
        ),
        "prediction_distribution": (
            results["predicted_sentiment"]
            .value_counts()
            .to_dict()
        ),
        "accuracy": float(accuracy),
        "macro_f1_all_three_classes": float(
            macro_f1_all_classes
        ),
        "macro_f1_present_gold_classes": float(
            macro_f1_present_classes
        ),
        "classification_report": report,
        "confusion_matrix_labels": all_labels,
        "confusion_matrix": matrix.tolist(),
        "limitation": (
            "Small provisional pilot dataset. "
            "Results do not establish generalized performance "
            "and do not measure aspect-opinion extraction."
        ),
    }

    metrics_path = (
        output_dir / "absa_sentiment_pilot_metrics.json"
    )

    metrics_path.write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    # STEP 6: DISPLAY RESULTS

    print("\n")
    print("=" * 60)
    print("CINEMIND ABSA SENTIMENT EVALUATION RESULTS")
    print("=" * 60)

    print(f"Examples evaluated: {len(results)}")

    print(f"Accuracy: {accuracy:.4f}")

    print(
        "Macro F1 (all 3 classes): "
        f"{macro_f1_all_classes:.4f}"
    )

    print(
        "Macro F1 (classes present in gold): "
        f"{macro_f1_present_classes:.4f}"
    )

    print("\nCLASSIFICATION REPORT")

    print(
        classification_report(
            y_true,
            y_pred,
            labels=all_labels,
            zero_division=0,
        )
    )

    print("\nCONFUSION MATRIX")
    print("Rows = Actual | Columns = Predicted")

    print(
        pd.DataFrame(
            matrix,
            index=all_labels,
            columns=all_labels,
        )
    )

    print("\nFILES SAVED")

    print(predictions_path)
    print(metrics_path)

    print("\nIMPORTANT:")
    print(
        "This evaluates sentiment classification only. "
        "It does not evaluate spaCy extraction performance."
    )

    print("\nEVALUATION COMPLETED!")


if __name__ == "__main__":
    main()
