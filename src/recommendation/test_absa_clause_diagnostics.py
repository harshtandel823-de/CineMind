
import spacy

nlp = spacy.load("en_core_web_sm")

reviews = [
    "The action sequences were exciting, but unnecessarily long.",
    "The suspense was brilliant, but the predictable screenplay ruined the experience."
]

for review in reviews:
    doc = nlp(review)

    print("\n" + "=" * 90)
    print("REVIEW:", review)
    print("=" * 90)

    print(
        f"{'TOKEN':<18} {'POS':<10} {'DEP':<12} "
        f"{'HEAD':<18} {'CHILDREN'}"
    )
    print("-" * 90)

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
            f"Text: {chunk.text:<35} "
            f"Root: {chunk.root.text}"
        )
