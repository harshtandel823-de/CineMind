
import spacy

nlp = spacy.load("en_core_web_sm")

reviews = [
    "The plot was predictable.",
    "The visual effects were stunning but inconsistent.",
    "The lead actor delivered a convincing and emotionally powerful performance.",
    "The story was neither original nor interesting."
]

for review in reviews:

    doc = nlp(review)

    print("\n" + "=" * 100)
    print("REVIEW:", review)
    print("=" * 100)

    print(
        f"{'TOKEN':<18} "
        f"{'POS':<10} "
        f"{'DEP':<12} "
        f"{'HEAD':<18} "
        f"{'CHILDREN'}"
    )

    print("-" * 100)

    for token in doc:

        children = ", ".join(
            f"{child.text} ({child.dep_})"
            for child in token.children
        )

        print(
            f"{token.text:<18} "
            f"{token.pos_:<10} "
            f"{token.dep_:<12} "
            f"{token.head.text:<18} "
            f"{children}"
        )

    print("\nNOUN CHUNKS:")

    for chunk in doc.noun_chunks:

        print(
            f"Text: {chunk.text:<55} "
            f"Root: {chunk.root.text}"
        )

        print(
            "Tokens:",
            [(token.text, token.pos_, token.dep_) for token in chunk]
        )
