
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

    for child in predicate.children:
        if child.dep_ in ("nsubj", "nsubjpass"):
            return child

    if predicate.dep_ == "conj":
        return get_subject(predicate.head)

    return None


def get_noun_phrase(subject, noun_chunks):

    for chunk in noun_chunks:
        if chunk.root == subject:
            return chunk.text

    return None


def get_opinion_phrase(token):

    modifiers = [
        child for child in token.children
        if child.dep_ in ("advmod", "neg")
    ]

    words = sorted(modifiers + [token], key=lambda item: item.i)

    return " ".join(word.text for word in words)


def extract_pairs(doc):

    pairs = []
    noun_chunks = list(doc.noun_chunks)

    for token in doc:

        aspect = None
        opinion = None

        # Rule 1: Adjectival predicate.
        if token.dep_ == "acomp":

            subject = get_subject(token.head)

            if subject is not None:
                aspect = get_noun_phrase(subject, noun_chunks)
                opinion = get_opinion_phrase(token)

        # Rule 2: Opinion adjective modifying a noun.
        elif token.dep_ == "amod":

            chunk = next(
                (
                    chunk for chunk in noun_chunks
                    if chunk.root == token.head
                ),
                None
            )

            # Exclude compound noun descriptors.
            if (
                chunk is not None
                and token.head.pos_ == "NOUN"
                and token.dep_ != "compound"
            ):
                aspect = chunk.text
                opinion = get_opinion_phrase(token)

        # Rule 3: Coordinated adjective or adverb.
        # Example: exciting, but unnecessarily long.
        elif token.dep_ == "conj" and token.pos_ in ("ADJ", "ADV"):

            subject = get_subject(token)

            if subject is not None:
                aspect = get_noun_phrase(subject, noun_chunks)
                opinion = get_opinion_phrase(token)

        if aspect and opinion:

            pairs.append({
                "aspect": aspect,
                "opinion": opinion,
                "token_position": token.i
            })

    # Remove duplicate aspect-opinion pairs.
    unique_pairs = []
    seen = set()

    for pair in pairs:

        key = (
            pair["aspect"].lower(),
            pair["opinion"].lower()
        )

        if key not in seen:
            seen.add(key)
            unique_pairs.append(pair)

    return unique_pairs


print("\nCINEMIND - DEPENDENCY BASED MAPPING V3")
print("=" * 85)

for index, review in enumerate(reviews, start=1):

    doc = nlp(review)
    pairs = extract_pairs(doc)

    print(f"\nREVIEW {index}: {review}")
    print("-" * 85)

    if not pairs:
        print("No aspect-opinion pairs detected.")

    for pair in pairs:
        print(
            f"Aspect: {pair['aspect']:<30} "
            f"Opinion: {pair['opinion']}"
        )

print("\nEXPERIMENT COMPLETED")
