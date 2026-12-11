
import spacy

nlp = spacy.load("en_core_web_sm")

reviews = [
    "The soundtrack was excellent, but some sound effects were irritating.",
    "Some sound effects were irritating.",
    "The sound effects were extremely irritating.",
    "The irritating sound effects ruined the experience."
]

for review in reviews:

    print("\n" + "=" * 80)
    print("REVIEW:", review)
    print("=" * 80)

    doc = nlp(review)

    for token in doc:

        print(
            f"{token.text:<18}"
            f" POS: {token.pos_:<10}"
            f" DEP: {token.dep_:<12}"
            f" HEAD: {token.head.text:<15}"
        )

    print("\nNOUN CHUNKS:")

    for chunk in doc.noun_chunks:
        print(chunk.text, "| Root:", chunk.root.text)
