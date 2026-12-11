
import spacy

nlp = spacy.load("en_core_web_sm")

reviews = [
    "The action sequences were exciting, but unnecessarily long.",
    "The cinematography was beautiful, but the lighting was too dark.",
    "The acting was phenomenal, although the character development was weak.",
    "The soundtrack was excellent, but some sound effects were irritating.",
    "The suspense was brilliant, but the predictable screenplay ruined the experience."
]

print("\nCINEMIND - OPINION DEPENDENCY ANALYSIS")
print("=" * 85)

for index, review in enumerate(reviews, start=1):

    doc = nlp(review)

    print(f"\nREVIEW {index}: {review}")
    print("-" * 85)

    for token in doc:

        print(
            f"Word: {token.text:<18} "
            f"POS: {token.pos_:<10} "
            f"Dependency: {token.dep_:<12} "
            f"Head: {token.head.text:<18}"
        )
