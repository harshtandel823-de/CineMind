
import spacy

nlp = spacy.load("en_core_web_sm")

reviews = [
    "The action sequences were exciting, but unnecessarily long.",
    "The cinematography was beautiful, but the lighting was too dark.",
    "The acting was phenomenal, although the character development was weak.",
    "The soundtrack was excellent, but some sound effects were irritating.",
    "The suspense was brilliant, but the predictable screenplay ruined the experience."
]


def extract_noun_aspects(doc):
    aspects = []

    for token in doc:
        if token.pos_ == "NOUN":
            # Include compound words:
            # action sequences, character development, sound effects
            phrase_tokens = [
                child for child in token.lefts
                if child.dep_ == "compound"
            ]

            phrase_tokens.append(token)
            phrase_tokens = sorted(
                phrase_tokens,
                key=lambda item: item.i
            )

            phrase = " ".join(
                item.text for item in phrase_tokens
            )

            aspects.append({
                "text": phrase,
                "root": token,
                "position": token.i
            })

    return aspects


def extract_opinion_words(doc):
    opinions = []

    for token in doc:
        if token.pos_ == "ADJ":
            opinions.append({
                "text": token.text,
                "position": token.i,
                "dependency": token.dep_,
                "head": token.head.text
            })

        elif token.pos_ == "ADV" and token.dep_ == "advmod":
            if token.head.pos_ in ("ADJ", "ADV"):
                opinions.append({
                    "text": token.text,
                    "position": token.i,
                    "dependency": token.dep_,
                    "head": token.head.text
                })

    return opinions


print("\nCINEMIND - OPINION TO ASPECT MAPPING")
print("=" * 85)

for index, review in enumerate(reviews, start=1):

    doc = nlp(review)

    aspects = extract_noun_aspects(doc)
    opinions = extract_opinion_words(doc)

    print(f"\nREVIEW {index}: {review}")
    print("-" * 85)

    print("Detected aspects:")
    for aspect in aspects:
        print(f"  - {aspect['text']}")

    print("\nDetected opinions:")
    for opinion in opinions:
        print(
            f"  - {opinion['text']} "
            f"(dependency: {opinion['dependency']}, "
            f"head: {opinion['head']})"
        )

    print("\nAspect-opinion mapping candidates:")

    for opinion in opinions:
        previous_aspects = [
            aspect for aspect in aspects
            if aspect["position"] < opinion["position"]
        ]

        if previous_aspects:
            nearest_aspect = max(
                previous_aspects,
                key=lambda aspect: aspect["position"]
            )

            print(
                f"  {nearest_aspect['text']} "
                f"<-- {opinion['text']}"
            )
        else:
            print(f"  Unmapped opinion: {opinion['text']}")

print("\nEXPERIMENT COMPLETED")
