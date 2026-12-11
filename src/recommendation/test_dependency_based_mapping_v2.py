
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


def get_opinion_phrase(token):

    modifiers = [
        child for child in token.children
        if child.dep_ in ("advmod", "neg")
    ]

    words = sorted(modifiers + [token], key=lambda item: item.i)

    return " ".join(word.text for word in words)


def get_noun_phrase(subject, noun_chunks):

    for chunk in noun_chunks:
        if chunk.root == subject:
            return chunk.text

    return None


def extract_pairs(doc):

    pairs = []
    noun_chunks = list(doc.noun_chunks)

    for token in doc:

        aspect = None
        opinion = None

        # Adjectival predicate:
        # cinematography was beautiful
        if token.dep_ == "acomp":

            subject = get_subject(token.head)

            if subject is not None:
                aspect = get_noun_phrase(subject, noun_chunks)
                opinion = get_opinion_phrase(token)

        # Adjectival modifier:
        # predictable screenplay
        elif token.dep_ == "amod":

            chunk = next(
                (
                    chunk for chunk in noun_chunks
                    if chunk.root == token.head
                ),
                None
            )

            # Exclude compound descriptors such as "sound"
            # in "sound effects".
            if chunk is not None and token.head.pos_ == "NOUN":
                aspect = chunk.text
                opinion = get_opinion_phrase(token)

        # Coordinated adjective:
        # exciting, but unnecessarily long
        elif token.dep_ == "conj" and token.pos_ == "ADJ":

            subject = get_subject(token)

            if subject is not None:
                aspect = get_noun_phrase(subject, noun_chunks)
                opinion = get_opinion_phrase(token)

        if aspect and opinion:

            pairs.append({
                "aspect": aspect,
                "opinion": opinion
            })

    return pairs


print("\nCINEMIND - DEPENDENCY BASED MAPPING V2")
print("=" * 85)

for index, review in enumerate(reviews, start=1):

    doc = nlp(review)
    pairs = extract_pairs(doc)

    print(f"\nREVIEW {index}: {review}")
    print("-" * 85)

    for pair in pairs:
        print(
            f"Aspect: {pair['aspect']:<30} "
            f"Opinion: {pair['opinion']}"
        )

print("\nEXPERIMENT COMPLETED")
