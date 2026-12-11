
import spacy
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

nlp = spacy.load("en_core_web_sm")
vader = SentimentIntensityAnalyzer()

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


def has_opinion_polarity(phrase):

    score = vader.polarity_scores(phrase)["compound"]

    return abs(score) >= 0.05


def extract_pairs(doc):

    pairs = []
    noun_chunks = list(doc.noun_chunks)

    for token in doc:

        aspect = None
        opinion = None

        # Rule 1: Adjectival predicate.
        # Example: cinematography was beautiful.
        if token.dep_ == "acomp":

            subject = get_subject(token.head)

            if subject is not None:
                aspect = get_noun_phrase(subject, noun_chunks)
                opinion = get_opinion_phrase(token)

        # Rule 2: Adjectival modifier.
        # Example: predictable screenplay.
        elif token.dep_ == "amod":

            chunk = next(
                (
                    chunk for chunk in noun_chunks
                    if chunk.root == token.head
                ),
                None
            )

            if chunk is not None:
                candidate = get_opinion_phrase(token)

                if has_opinion_polarity(candidate):
                    aspect = chunk.text
                    opinion = candidate

        # Rule 3: Coordinated adjective/adverb.
        # Example: exciting, but unnecessarily long.
        elif token.dep_ == "conj" and token.pos_ in ("ADJ", "ADV"):

            subject = get_subject(token)

            if subject is not None:
                aspect = get_noun_phrase(subject, noun_chunks)
                opinion = get_opinion_phrase(token)

        # Rule 4: Opinion-bearing verb.
        # Example: sound effects were irritating.
        #
        # Exclude verbs with a direct object, such as:
        # screenplay ruined the experience.
        elif token.pos_ == "VERB" and token.dep_ in ("ROOT", "conj"):

            subject = get_subject(token)

            has_direct_object = any(
                child.dep_ in ("dobj", "obj")
                for child in token.children
            )

            if subject is not None and not has_direct_object:

                aspect = get_noun_phrase(subject, noun_chunks)
                opinion = get_opinion_phrase(token)

        if aspect and opinion:

            pairs.append({
                "aspect": aspect,
                "opinion": opinion,
                "polarity_signal": vader.polarity_scores(opinion)["compound"]
            })

    # Remove duplicate pairs.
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


print("\nCINEMIND - DEPENDENCY BASED MAPPING V4")
print("=" * 90)

for index, review in enumerate(reviews, start=1):

    doc = nlp(review)
    pairs = extract_pairs(doc)

    print(f"\nREVIEW {index}: {review}")
    print("-" * 90)

    for pair in pairs:

        print(
            f"Aspect: {pair['aspect']:<30} "
            f"Opinion: {pair['opinion']:<25} "
            f"VADER: {pair['polarity_signal']:.3f}"
        )

print("\nEXPERIMENT COMPLETED")
