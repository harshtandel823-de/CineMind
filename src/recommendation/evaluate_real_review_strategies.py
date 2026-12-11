
import pandas as pd
from transformers import pipeline
import spacy

from test_complete_absa_pipeline import (
    extract_aspect_opinion_pairs,
    build_predicate_evidence,
    get_subject
)

print("\nCINEMIND - CORRECTED ABSA INPUT STRATEGY EVALUATION")
print("=" * 80)

nlp = spacy.load("en_core_web_sm")

MODEL_NAME = "yangheng/deberta-v3-base-absa-v1.1"

classifier = pipeline(
    "text-classification",
    model=MODEL_NAME
)

# ---------------------------------------------------------
# 1. TEST REVIEWS
# ---------------------------------------------------------

reviews = [
    "The action sequences were exciting, but unnecessarily long.",
    "The cinematography was beautiful, but the lighting was too dark.",
    "The acting was phenomenal, although the character development was weak.",
    "The soundtrack was excellent, but some sound effects were irritating.",
    "The suspense was brilliant, but the screenplay was predictable.",
    "Some sound effects were irritating.",
    "The sound effects were extremely irritating.",
    "The irritating sound effects ruined the experience.",
    "The dialogue was not engaging.",
    "The music was not distracting, and the background score was beautiful.",
    "The plot was predictable, but the performances were outstanding.",
    "The visual effects were stunning, but inconsistent.",
    "The editing was choppy, and the pacing was painfully slow.",
    "The lead actor was convincing, and the performance was emotionally powerful.",
    "The characters were poorly written, but the cinematography was breathtaking.",
    "The story was neither original nor interesting."
]


# ---------------------------------------------------------
# 2. SENTIMENT PREDICTION
# ---------------------------------------------------------

def predict_sentiment(text, aspect):

    result = classifier(
        text,
        text_pair=aspect
    )[0]

    return {
        "sentiment": result["label"].capitalize(),
        "confidence": round(float(result["score"]), 4)
    }


# ---------------------------------------------------------
# 3. FOCUSED EVIDENCE CONSTRUCTION
# ---------------------------------------------------------

def build_focused_evidence(doc, pair):

    """
    Construct focused evidence using the original dependency
    structure wherever possible.

    Preserve:
    - Original auxiliary verbs
    - Negation
    - Intensifiers
    - Coordinated opinion context
    - Neither/nor constructions
    """

    aspect = pair["aspect"].lower()
    opinion = pair["opinion"].lower()

    noun_chunks = list(doc.noun_chunks)

    # -----------------------------------------------------
    # A. Find the aspect head
    # -----------------------------------------------------

    aspect_tokens = [
        token for token in doc
        if token.text.lower() in aspect.split()
    ]

    if not aspect_tokens:
        return pair["evidence"]

    # Prefer the noun/proper-noun token matching the aspect.
    subject = next(
        (
            token for token in reversed(aspect_tokens)
            if token.pos_ in ("NOUN", "PROPN")
        ),
        None
    )

    if subject is None:
        return pair["evidence"]

    # -----------------------------------------------------
    # B. Find the opinion token
    # -----------------------------------------------------

    opinion_words = opinion.split()

    opinion_tokens = [
        token for token in doc
        if token.text.lower() in opinion_words
    ]

    if not opinion_tokens:
        return pair["evidence"]

    opinion_token = opinion_tokens[-1]

    # -----------------------------------------------------
    # C. Find the governing predicate
    # -----------------------------------------------------

    predicate = opinion_token

    # For adjectives/adverbs attached to a predicate,
    # move to their governing predicate when appropriate.
    if (
        opinion_token.dep_ in ("acomp", "advmod")
        and opinion_token.head.pos_ in ("AUX", "VERB")
    ):
        predicate = opinion_token

    # -----------------------------------------------------
    # D. Reuse existing clause-specific evidence builder
    # -----------------------------------------------------

    grammatical_subject = get_subject(
        predicate.head
        if predicate.dep_ in ("acomp", "advmod")
        else predicate
    )

    if grammatical_subject is not None:

        try:
            evidence = build_predicate_evidence(
                predicate,
                grammatical_subject
            )

            if evidence.strip():
                return evidence.strip()

        except Exception:
            pass

    # -----------------------------------------------------
    # E. Safe fallback: use existing extracted evidence
    # -----------------------------------------------------

    return pair["evidence"]


# ---------------------------------------------------------
# 4. RUN EVALUATION
# ---------------------------------------------------------

results = []

for review_id, sentence in enumerate(reviews, start=1):

    print("\n" + "=" * 80)
    print(f"REVIEW {review_id}: {sentence}")
    print("=" * 80)

    doc = nlp(sentence)

    pairs = extract_aspect_opinion_pairs(doc)

    if not pairs:
        print("No aspect-opinion pairs extracted.")
        continue

    for pair_id, pair in enumerate(pairs, start=1):

        aspect = pair["aspect"]
        opinion = pair["opinion"]

        original_evidence = sentence
        extracted_evidence = pair["evidence"]

        focused_evidence = build_focused_evidence(
            doc,
            pair
        )

        # Strategy A
        original_result = predict_sentiment(
            original_evidence,
            aspect
        )

        # Strategy B
        extracted_result = predict_sentiment(
            extracted_evidence,
            aspect
        )

        # Strategy C
        focused_result = predict_sentiment(
            focused_evidence,
            aspect
        )

        print(f"\nPAIR {pair_id}")
        print("-" * 60)

        print("Aspect:", aspect)
        print("Opinion:", opinion)

        print("\nOriginal:", original_evidence)
        print("Extracted evidence:", extracted_evidence)
        print("Focused evidence:", focused_evidence)

        print("\nPredictions:")

        print(
            "Original:",
            original_result["sentiment"],
            original_result["confidence"]
        )

        print(
            "Extracted:",
            extracted_result["sentiment"],
            extracted_result["confidence"]
        )

        print(
            "Focused:",
            focused_result["sentiment"],
            focused_result["confidence"]
        )

        results.append({

            "review_id": review_id,
            "pair_id": pair_id,

            "aspect": aspect,
            "opinion": opinion,

            "original_sentence": original_evidence,
            "extracted_evidence": extracted_evidence,
            "focused_evidence": focused_evidence,

            "original_sentiment": original_result["sentiment"],
            "original_confidence": original_result["confidence"],

            "extracted_sentiment": extracted_result["sentiment"],
            "extracted_confidence": extracted_result["confidence"],

            "focused_sentiment": focused_result["sentiment"],
            "focused_confidence": focused_result["confidence"]

        })


# ---------------------------------------------------------
# 5. SAVE RESULTS
# ---------------------------------------------------------

df = pd.DataFrame(results)

output_path = (
    "data/evaluation/"
    "absa_corrected_three_strategy_results.csv"
)

df.to_csv(output_path, index=False)


# ---------------------------------------------------------
# 6. SUMMARY
# ---------------------------------------------------------

print("\n" + "=" * 80)
print("CORRECTED THREE-STRATEGY SUMMARY")
print("=" * 80)

print("Total extracted pairs:", len(df))

if not df.empty:

    columns = [
        "original_sentiment",
        "extracted_sentiment",
        "focused_sentiment"
    ]

    for column in columns:

        print(f"\n{column}")
        print(df[column].value_counts())

    print("\nPAIRWISE AGREEMENT")

    comparisons = [
        ("Original vs Extracted",
         "original_sentiment",
         "extracted_sentiment"),

        ("Original vs Focused",
         "original_sentiment",
         "focused_sentiment"),

        ("Extracted vs Focused",
         "extracted_sentiment",
         "focused_sentiment")
    ]

    for label, first, second in comparisons:

        agreement = (
            df[first] == df[second]
        ).sum()

        print(
            f"{label}: {agreement}/{len(df)}"
        )

print("\nSaved:", output_path)
print("Production ABSA pipeline was not modified.")
print("No preference profile was modified.")
