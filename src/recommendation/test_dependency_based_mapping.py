
import spacy

nlp = spacy.load("en_core_web_sm")

reviews = [
    "The action sequences were exciting, but unnecessarily long.",
    "The cinematography was beautiful, but the lighting was too dark.",
    "The acting was phenomenal, although the character development was weak.",
    "The soundtrack was excellent, but some sound effects were irritating.",
    "The suspense was brilliant, but the predictable screenplay ruined the experience."
]


def get_subject(predicate):
    """Find the grammatical subject associated with a predicate."""

    for child in predicate.children:
        if child.dep_ in ("nsubj", "nsubjpass"):
            return child

    # Handle coordinated predicates such as:
    # exciting, but unnecessarily long
    if predicate.dep_ == "conj":
        return get_subject(predicate.head)

    return None


def get_opinion_phrase(token):
    """Combine an opinion word with its modifiers."""

    modifiers = [
        child for child in token.children
        if child.dep_ in ("advmod", "neg")
    ]

    words = sorted(modifiers + [token], key=lambda item: item.i)

    return " ".join(word.text for word in words)


def extract_aspect_opinion_pairs(doc):

    pairs = []

    # Extract complete noun phrases.
    noun_chunks = list(doc.noun_chunks)

    for token in doc:

        aspect = None
        opinion = None

        # Case 1: Adjectival predicate.
        # Example: cinematography was beautiful.
        if token.dep_ == "acomp":

            subject = get_subject(token.head)

            if subject is not None:
                opinion = get_opinion_phrase(token)

                matching_chunks = [
                    chunk for chunk in noun_chunks
                    if chunk.root == subject
                ]

                if matching_chunks:
                    aspect = matching_chunks[0].text

        # Case 2: Adjective modifying a noun.
        # Example: predictable screenplay.
        elif token.dep_ == "amod":

            # Exclude adjectives that are simply part of a
            # noun phrase, such as "sound" in "sound effects".
            matching_chunks = [
                chunk for chunk in noun_chunks
                if chunk.start <= token.i < chunk.end
            ]

            if matching_chunks:
                chunk = matching_chunks[0]

                # Only treat the adjective as an opinion when
                # it modifies the noun phrase's main noun.
                if token.head == chunk.root:
                    aspect = chunk.text
                    opinion = get_opinion_phrase(token)

        # Case 3: Opinion-bearing verb.
        # Example: sound effects were irritating.
        elif token.pos_ == "VERB" and token.dep_ in (
            "ROOT", "conj", "ccomp", "advcl"
        ):

            subject = get_subject(token)

            if subject is not None:
                matching_chunks = [
                    chunk for chunk in noun_chunks
                    if chunk.root == subject
                ]

                if matching_chunks:
                    aspect = matching_chunks[0].text
                    opinion = get_opinion_phrase(token)

        # Case 4: Incomplete coordinated opinion.
        # Example: exciting, but unnecessarily long.
        elif token.dep_ == "conj" and token.pos_ in ("ADJ", "ADV"):

            subject = get_subject(token)

            if subject is not None:
                matching_chunks = [
                    chunk for chunk in noun_chunks
                    if chunk.root == subject
                ]

                if matching_chunks:
                    aspect = matching_chunks[0].text
                    opinion = get_opinion_phrase(token)

        if aspect and opinion:
            pairs.append({
                "aspect": aspect,
                "opinion": opinion
            })

    return pairs


print("\nCINEMIND - DEPENDENCY BASED ASPECT-OPINION MAPPING")
print("=" * 85)

for index, review in enumerate(reviews, start=1):

    doc = nlp(review)

    print(f"\nREVIEW {index}: {review}")
    print("-" * 85)

    print("Detected noun phrases:")

    for chunk in doc.noun_chunks:
        print(f"  - {chunk.text}")

    pairs = extract_aspect_opinion_pairs(doc)

    print("\nAspect-opinion pairs:")

    if not pairs:
        print("  No pairs detected.")

    for pair in pairs:
        print(
            f"  Aspect: {pair['aspect']:<25} "
            f"Opinion: {pair['opinion']}"
        )

print("\nEXPERIMENT COMPLETED")
