
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "recommendation"))

import absa_service

failures = 0


def check(name, condition):
    global failures
    print(("PASS: " if condition else "FAIL: ") + name)
    if not condition:
        failures += 1


def pair(aspect, opinion, sentence, evidence=None):
    return {
        "aspect": aspect,
        "opinion": opinion,
        "sentence": sentence,
        "evidence": evidence or sentence,
    }


rr = absa_service.rejection_reason

LAST_SENTENCE = (
    "Overall, I loved the acting and visual presentation, "
    "although the pacing could have been much better."
)

print("\n1. FILTER UNIT CHECKS (no models)")
print("-" * 70)

check(
    "'lead' rejected",
    rr(pair(
        "the actors",
        "lead",
        "The movie had excellent performances from the lead actors."
    )) == "non_evaluative_modifier"
)

check(
    "'second' rejected",
    rr(pair(
        "the half",
        "second",
        "The screenplay was predictable in the second half."
    )) == "non_evaluative_modifier"
)

check(
    "'acting' as a modifier rejected",
    rr(pair("presentation", "acting", LAST_SENTENCE))
    == "non_evaluative_modifier"
)

check(
    "'visual' as a modifier rejected",
    rr(pair("presentation", "visual", LAST_SENTENCE))
    == "non_evaluative_modifier"
)

check(
    "'could have been much better' rejected as hedged",
    rr(pair(
        "the pacing",
        "much better",
        LAST_SENTENCE,
        "the pacing been much better",
    )) == "hedged_statement"
)

check(
    "hedge in a later clause does not reject an earlier clause",
    rr(pair(
        "The acting",
        "great",
        "The acting was great, although the pacing could have been better.",
    )) is None
)

check(
    "plain comparative not treated as hedged",
    rr(pair(
        "The pacing",
        "better",
        "The pacing was much better than expected.",
    )) is None
)

check(
    "'could not be better' not treated as hedged",
    rr(pair(
        "The acting",
        "better",
        "The acting could not be better.",
    )) is None
)

check(
    "genuine opinion not rejected",
    rr(pair(
        "The acting",
        "phenomenal",
        "The acting was phenomenal.",
    )) is None
)

print("\n2. REGRESSION SUITE: NO PAIR SHOULD BE REJECTED (loads models)")
print("-" * 70)

module = absa_service.load_absa_pipeline()
collateral = []

for review in module.reviews:
    rows = absa_service.analyse_review(
        review,
        confidence_threshold=0.0,
        pipeline_module=module,
    )

    for row in rows:
        if not row["accepted"]:
            collateral.append(
                (review, row["aspect"], row["opinion"], row["reason"])
            )

for review, aspect, opinion, reason in collateral:
    print(
        f"  REJECTED: {aspect!r} / {opinion!r} ({reason})\n"
        f"    in: {review}"
    )

check(
    "no regression-suite pair rejected by the filters",
    not collateral,
)

print("\n3. THE REVIEW THAT EXPOSED THE ERRORS")
print("-" * 70)

LONG_REVIEW = (
    "The movie had a gripping storyline and excellent performances from "
    "the lead actors. The cinematography was visually stunning, and the "
    "background music created a brilliant atmosphere. However, the action "
    "sequences were unnecessarily long, and some scenes felt repetitive. "
    "The screenplay was predictable in the second half, but the "
    "unexpected twist near the ending made the movie enjoyable. Overall, "
    "I loved the acting and visual presentation, although the pacing "
    "could have been much better."
)

rows = absa_service.analyse_review(
    LONG_REVIEW,
    pipeline_module=module,
)

print(f"{'aspect':<22}{'opinion':<20}{'sentiment':<10}{'conf':>7}  status")

for row in rows:
    confidence = (
        f"{row['confidence']:.3f}"
        if row["confidence"] is not None
        else "-"
    )
    print(
        f"{row['aspect']:<22}{row['opinion']:<20}"
        f"{str(row['sentiment']):<10}{confidence:>7}  {row['reason']}"
    )

accepted = [row for row in rows if row["accepted"]]

check(
    "no accepted pair has a non-evaluative modifier as its opinion",
    not any(
        row["opinion"].lower().split()[-1]
        in absa_service.NON_EVALUATIVE_MODIFIERS
        for row in accepted
    ),
)

check(
    "no accepted pair is about pacing",
    not any("pacing" in row["aspect"].lower() for row in accepted),
)

genuine = {
    "gripping",
    "excellent",
    "visually stunning",
    "brilliant",
    "unexpected",
    "repetitive",
}

accepted_opinions = {row["opinion"].lower() for row in accepted}

check(
    "genuine opinions are still accepted",
    genuine <= accepted_opinions,
)

print(
    "\nRESULT:",
    "ALL CHECKS PASSED" if failures == 0 else "FAILURES FOUND",
)

sys.exit(1 if failures else 0)
