import hashlib
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "recommendation"))

import specific_preference_profile as sp
import profile_updater as pu

REAL_DIR = ROOT / "data" / "movies" / "processed" / "user_profiles"

EXPECTED_HASHES = {
    "test_user_001.json":
        "0330C8C6AD8A01E4CFC14B440C22685569DABEE3C2C4FACA7E345B2C983CDEB6",
    "cinemind_integration_test_v2.json":
        "085CFE26F8E187893DADC8201EC7E7A42E8C97FDA76F41925C29F6114BD889A6",
}

failures = 0


def check(name, condition):
    global failures
    print(("PASS: " if condition else "FAIL: ") + name)
    if not condition:
        failures += 1


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


# Real profiles must match the recorded hashes BEFORE the test.
for name, expected in EXPECTED_HASHES.items():
    check(f"before: {name} matches recorded hash",
          file_hash(REAL_DIR / name) == expected)

REVIEW = "The action sequences were exciting, but unnecessarily long."

# Pairs copied from the real absa_service output.
PAIRS = [
    {
        "aspect": "The action sequences",
        "opinion": "exciting",
        "evidence": "The action sequences were exciting",
        "sentence": REVIEW,
        "sentiment": "positive",
        "confidence": 0.9942,
        "accepted": True,
        "reason": "accepted",
    },
    {
        "aspect": "The action sequences",
        "opinion": "unnecessarily long",
        "evidence": "The action sequences were unnecessarily long",
        "sentence": REVIEW,
        "sentiment": "negative",
        "confidence": 0.9977,
        "accepted": True,
        "reason": "accepted",
    },
]

# Hand-built low-confidence pair (confidence value is illustrative).
LOW_CONFIDENCE_REVIEW = "The dialogue was not engaging."
LOW_CONFIDENCE_PAIRS = [{
    "aspect": "The dialogue",
    "opinion": "not engaging",
    "evidence": "The dialogue was not engaging",
    "sentence": LOW_CONFIDENCE_REVIEW,
    "sentiment": "negative",
    "confidence": 0.55,
    "accepted": False,
    "reason": "below_confidence_threshold",
}]

with tempfile.TemporaryDirectory() as tmp:

    tmp_dir = Path(tmp)
    sp.PROFILE_DIR = tmp_dir
    sp.LEGACY_PROFILE_DIR = tmp_dir

    legacy = {"preferences": {
        "action": {"positive": 2, "negative": 0, "score": 1.0}
    }}
    (tmp_dir / "unit_user.json").write_text(
        json.dumps(legacy), encoding="utf-8"
    )

    saved_path = tmp_dir / "unit_user_v2.json"

    # 1. First submission.
    _, summary = pu.update_profile_from_review(
        "unit_user", REVIEW, PAIRS
    )
    check("first submission stores 2 pairs",
          summary["status"] == "updated" and summary["stored"] == 2)

    saved = json.loads(saved_path.read_text(encoding="utf-8"))
    specifics = saved["specific_preferences"]

    print("\nStored entries:")
    for key, entry in specifics.items():
        print(f"  {key} -> +{entry['positive']} "
              f"-{entry['negative']} ={entry['neutral']}")
    print()

    check("legacy preferences preserved",
          saved["legacy_preferences"] == legacy["preferences"])
    check("two distinct specific entries", len(specifics) == 2)
    check("positive and negative opinions both preserved",
          sum(1 for e in specifics.values()
              if e["positive"] == 1 and e["negative"] == 0) == 1
          and sum(1 for e in specifics.values()
                  if e["negative"] == 1 and e["positive"] == 0) == 1)
    check("evidence recorded on every entry",
          all(len(e.get("evidence", [])) == 1 for e in specifics.values()))
    check("no temp file left behind", not list(tmp_dir.glob("*.tmp")))

    # 2. Exact resubmission.
    _, summary = pu.update_profile_from_review(
        "unit_user", REVIEW, PAIRS
    )
    after_repeat = json.loads(saved_path.read_text(encoding="utf-8"))
    check("exact resubmission detected as duplicate",
          summary["status"] == "duplicate")
    check("exact resubmission leaves file unchanged",
          after_repeat == saved)

    # 3. Same review, different case and spacing.
    variant = "  THE ACTION sequences were exciting,   but unnecessarily long. "
    _, summary = pu.update_profile_from_review(
        "unit_user", variant, PAIRS
    )
    after_variant = json.loads(saved_path.read_text(encoding="utf-8"))
    check("case/whitespace variant detected as duplicate",
          summary["status"] == "duplicate" and after_variant == saved)

    # 4. Low-confidence pair is skipped, not stored.
    _, summary = pu.update_profile_from_review(
        "unit_user", LOW_CONFIDENCE_REVIEW, LOW_CONFIDENCE_PAIRS
    )
    after_low = json.loads(saved_path.read_text(encoding="utf-8"))
    check("low-confidence pair skipped",
          summary["stored"] == 0 and summary["skipped"] == 1)
    check("low-confidence pair adds no specific preference",
          after_low["specific_preferences"] == saved["specific_preferences"])

    # 5. Guards.
    try:
        pu.update_profile_from_review("test_user_001", REVIEW, PAIRS)
        check("protected profile rejected", False)
    except ValueError:
        check("protected profile rejected", True)

    try:
        sp.save_extended_profile("../escape", {})
        check("invalid user ID rejected by save", False)
    except ValueError:
        check("invalid user ID rejected by save", True)

# Real profiles must be unchanged AFTER the test.
for name, expected in EXPECTED_HASHES.items():
    check(f"after: {name} unchanged",
          file_hash(REAL_DIR / name) == expected)

print("\nRESULT:", "ALL CHECKS PASSED" if failures == 0 else "FAILURES FOUND")
sys.exit(1 if failures else 0)