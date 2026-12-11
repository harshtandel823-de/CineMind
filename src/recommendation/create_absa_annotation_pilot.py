
import csv
from pathlib import Path

OUTPUT_DIR = Path("data/evaluation")
OUTPUT_FILE = OUTPUT_DIR / "absa_annotation_pilot.csv"

annotations = [
    {
        "review_id": "0_10.txt",
        "source_label": "pos",
        "evidence": "Kutcher played the character of Jake Fischer very well",
        "aspect": "acting",
        "opinion": "very well",
        "proposed_sentiment": "Positive",
        "human_sentiment": "",
        "predicted_sentiment": "",
        "confidence": "",
    },
    {
        "review_id": "0_10.txt",
        "source_label": "pos",
        "evidence": "Kevin Costner played Ben Randall with such professionalism",
        "aspect": "acting",
        "opinion": "such professionalism",
        "proposed_sentiment": "Positive",
        "human_sentiment": "",
        "predicted_sentiment": "",
        "confidence": "",
    },
    {
        "review_id": "0_10.txt",
        "source_label": "pos",
        "evidence": "were moved to tears during the second half",
        "aspect": "emotional impact",
        "opinion": "moved to tears",
        "proposed_sentiment": "Positive",
        "human_sentiment": "",
        "predicted_sentiment": "",
        "confidence": "",
    },
    {
        "review_id": "0_2.txt",
        "source_label": "neg",
        "evidence": "Once again Mr. Costner has dragged out a movie for far longer than necessary.",
        "aspect": "pacing",
        "opinion": "far longer than necessary",
        "proposed_sentiment": "Negative",
        "human_sentiment": "",
        "predicted_sentiment": "",
        "confidence": "",
    },
    {
        "review_id": "0_2.txt",
        "source_label": "neg",
        "evidence": "Aside from the terrific sea rescue sequences",
        "aspect": "action sequences",
        "opinion": "terrific",
        "proposed_sentiment": "Positive",
        "human_sentiment": "",
        "predicted_sentiment": "",
        "confidence": "",
    },
    {
        "review_id": "0_2.txt",
        "source_label": "neg",
        "evidence": "I just did not care about any of the characters",
        "aspect": "characters",
        "opinion": "did not care",
        "proposed_sentiment": "Negative",
        "human_sentiment": "",
        "predicted_sentiment": "",
        "confidence": "",
    },
    {
        "review_id": "0_2.txt",
        "source_label": "neg",
        "evidence": "The character we should really care about is a very cocky, overconfident Ashton Kutcher.",
        "aspect": "character portrayal",
        "opinion": "cocky, overconfident",
        "proposed_sentiment": "Negative",
        "human_sentiment": "",
        "predicted_sentiment": "",
        "confidence": "",
    },
    {
        "review_id": "0_2.txt",
        "source_label": "neg",
        "evidence": "We are told why Kutcher is driven to be the best with no prior inkling or foreshadowing.",
        "aspect": "foreshadowing",
        "opinion": "no prior inkling or foreshadowing",
        "proposed_sentiment": "Negative",
        "human_sentiment": "",
        "predicted_sentiment": "",
        "confidence": "",
    },
]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

fieldnames = [
    "review_id",
    "source_label",
    "evidence",
    "aspect",
    "opinion",
    "proposed_sentiment",
    "human_sentiment",
    "predicted_sentiment",
    "confidence",
]

with OUTPUT_FILE.open("w", newline="", encoding="utf-8-sig") as file:
    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(annotations)

print("=" * 65)
print("CINEMIND - ABSA ANNOTATION PILOT")
print("=" * 65)
print(f"Annotations created: {len(annotations)}")
print(f"Output file: {OUTPUT_FILE}")
print("Human labels: Pending manual verification")
print("Model predictions: Pending")
print("=" * 65)
