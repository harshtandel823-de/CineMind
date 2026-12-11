
"""
CineMind ABSA - Extraction Diagnostic Runner

Reuses the exact spaCy extraction functions and 16 regression
sentences from test_complete_absa_pipeline.py.

Does not load DeBERTa or modify the preference profile.
"""

import ast
import csv
from pathlib import Path

import spacy


SOURCE_FILE = Path(
    "src/recommendation/test_complete_absa_pipeline.py"
)

OUTPUT_DIR = Path(
    "data/evaluation/absa_extraction_diagnostics"
)

OUTPUT_FILE = (
    OUTPUT_DIR / "absa_extraction_diagnostics.csv"
)

FUNCTION_NAMES = {
    "get_subject",
    "get_noun_phrase",
    "get_aspect_from_amod",
    "get_opinion_phrase",
    "build_predicate_evidence",
    "extract_aspect_opinion_pairs",
    "print_dependency_structure",
}


def load_existing_extractor(source_path):

    if not source_path.exists():
        raise FileNotFoundError(
            f"Could not find {source_path}. "
            "Run from project root."
        )

    source = source_path.read_text(encoding="utf-8")
    tree = ast.parse(source)

    function_nodes = [
        node for node in tree.body
        if isinstance(
            node,
            (ast.FunctionDef, ast.AsyncFunctionDef)
        )
        and node.name in FUNCTION_NAMES
    ]

    found = {node.name for node in function_nodes}
    missing = FUNCTION_NAMES - found

    if missing:
        raise ValueError(
            f"Missing functions: {sorted(missing)}"
        )

    reviews_node = None

    for node in tree.body:

        if isinstance(node, (ast.Assign, ast.AnnAssign)):

            targets = (
                node.targets
                if isinstance(node, ast.Assign)
                else [node.target]
            )

            if any(
                isinstance(target, ast.Name)
                and target.id == "reviews"
                for target in targets
            ):
                reviews_node = node
                break

    if reviews_node is None:
        raise ValueError(
            "Could not find the reviews regression list."
        )

    reviews = ast.literal_eval(reviews_node.value)

    module = ast.Module(
        body=function_nodes,
        type_ignores=[]
    )

    ast.fix_missing_locations(module)

    namespace = {}

    exec(
        compile(module, str(source_path), "exec"),
        namespace
    )

    return (
        namespace["extract_aspect_opinion_pairs"],
        reviews
    )


def main():

    print("\nCINEMIND - ABSA EXTRACTION DIAGNOSTICS")
    print("=" * 70)

    extractor, reviews = load_existing_extractor(
        SOURCE_FILE
    )

    print("Loading spaCy model: en_core_web_sm")

    nlp = spacy.load("en_core_web_sm")

    print(
        f"Loaded {len(reviews)} regression sentences."
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    rows = []

    for review_number, review in enumerate(
        reviews,
        start=1
    ):

        doc = nlp(review)

        pairs = extractor(doc)

        print("\n" + "-" * 70)
        print(f"TEST {review_number}: {review}")

        if not pairs:

            print("No aspect-opinion pairs extracted.")

            rows.append({
                "test_id": review_number,
                "review": review,
                "pair_number": 0,
                "aspect": "",
                "opinion": "",
                "evidence": "",
                "sentence": "",
                "extraction_count": 0,
            })

            continue

        for pair_number, pair in enumerate(
            pairs,
            start=1
        ):

            print(
                f"Pair {pair_number}: "
                f"Aspect={pair['aspect']!r} | "
                f"Opinion={pair['opinion']!r}"
            )

            print(
                f"Evidence: {pair['evidence']}"
            )

            rows.append({
                "test_id": review_number,
                "review": review,
                "pair_number": pair_number,
                "aspect": pair["aspect"],
                "opinion": pair["opinion"],
                "evidence": pair["evidence"],
                "sentence": pair["sentence"],
                "extraction_count": len(pairs),
            })

    fieldnames = [
        "test_id",
        "review",
        "pair_number",
        "aspect",
        "opinion",
        "evidence",
        "sentence",
        "extraction_count",
    ]

    with OUTPUT_FILE.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(rows)

    total_pairs = sum(
        1 for row in rows
        if row["pair_number"] > 0
    )

    empty_tests = sum(
        1 for row in rows
        if row["pair_number"] == 0
    )

    print("\n" + "=" * 70)
    print("EXTRACTION DIAGNOSTICS COMPLETED")

    print(f"Regression sentences: {len(reviews)}")
    print(f"Extracted pairs: {total_pairs}")
    print(f"Sentences with no extracted pair: {empty_tests}")

    print(f"Saved results: {OUTPUT_FILE}")

    print("\nNOTE:")
    print(
        "These are diagnostic outputs, not precision/recall/F1 "
        "metrics. Compare them with exact human-verified "
        "aspect and opinion spans before calculating metrics."
    )


if __name__ == "__main__":
    main()
