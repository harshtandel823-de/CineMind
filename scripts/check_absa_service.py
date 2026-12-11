import contextlib
import io
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "recommendation"))

import absa_service

failures = 0

# 1. Importing the service must not load models.
if "test_complete_absa_pipeline" in sys.modules:
    print("FAIL: importing absa_service loaded the pipeline.")
    failures += 1
else:
    print("PASS: importing absa_service is side-effect free.")

# 2. Load the pipeline once.
start = time.perf_counter()
module = absa_service.load_absa_pipeline()
print(f"Pipeline load time: {time.perf_counter() - start:.1f}s")

# 3. Parity with the verified pipeline on the 16 regression reviews.
mismatches = 0

for review in module.reviews:

    with contextlib.redirect_stdout(io.StringIO()):
        expected = module.analyse_review(review)

    got = absa_service.analyse_review(
        review,
        confidence_threshold=0.0,
        pipeline_module=module,
    )

    expected_keys = [
        (
            item["aspect"],
            item["opinion"],
            item["evidence"],
            absa_service.map_sentiment(item["sentiment"]),
            round(item["confidence"], 6),
        )
        for item in expected
    ]

    got_keys = [
        (
            item["aspect"],
            item["opinion"],
            item["evidence"],
            item["sentiment"],
            round(item["confidence"], 6),
        )
        for item in got
    ]

    if expected_keys != got_keys:
        mismatches += 1
        print(f"MISMATCH: {review}")

if mismatches:
    print(f"FAIL: {mismatches} of {len(module.reviews)} reviews differ.")
    failures += 1
else:
    print(
        f"PASS: adapter matches verified pipeline on "
        f"{len(module.reviews)} regression reviews."
    )

# 4. Mixed-opinion example from the handoff.
review = "The action sequences were exciting, but unnecessarily long."
rows = absa_service.analyse_review(review, pipeline_module=module)

print(f"\nReview: {review}")
for row in rows:
    print(
        f"  aspect={row['aspect']!r} | opinion={row['opinion']!r} | "
        f"sentiment={row['sentiment']} | "
        f"confidence={row['confidence']:.4f} | "
        f"accepted={row['accepted']}\n"
        f"    evidence={row['evidence']!r}"
    )

opinions = {
    row["opinion"].lower()
    for row in rows
    if row["aspect"].lower().endswith("action sequences")
}

if len(opinions) >= 2:
    print("PASS: both opinions about 'action sequences' were preserved.")
else:
    print("FAIL: mixed opinions were not both preserved.")
    failures += 1

print("\nRESULT:", "ALL CHECKS PASSED" if failures == 0 else "FAILURES FOUND")
sys.exit(1 if failures else 0)