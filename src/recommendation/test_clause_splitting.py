
import re


def split_into_clauses(review):

    # Split around contrast and conjunction markers.
    pattern = r"\b(?:but|although|however|whereas|yet)\b"

    clauses = re.split(
        pattern,
        review,
        flags=re.IGNORECASE
    )

    return [
        clause.strip(" ,.")
        for clause in clauses
        if clause.strip(" ,.")
    ]


reviews = [
    "The action sequences were exciting, but unnecessarily long.",

    "The cinematography was beautiful, but the lighting was too dark.",

    "The acting was phenomenal, although the character development was weak.",

    "The soundtrack was excellent, but some sound effects were irritating.",

    "The suspense was brilliant, but the predictable screenplay ruined the experience."
]


print("\nCINEMIND - CLAUSE SPLITTING TEST")
print("=" * 75)

for index, review in enumerate(reviews, start=1):

    print(f"\nREVIEW {index}: {review}")

    clauses = split_into_clauses(review)

    for clause_index, clause in enumerate(clauses, start=1):
        print(f"  Clause {clause_index}: {clause}")
