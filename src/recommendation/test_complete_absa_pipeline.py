
import spacy
from transformers import pipeline


print("\nCINEMIND - ABSA COORDINATED CLAUSE DIAGNOSTICS")
print("=" * 85)


# ---------------------------------------------------------
# 1. LOAD MODELS
# ---------------------------------------------------------

nlp = spacy.load("en_core_web_sm")

classifier = pipeline(
    "text-classification",
    model="yangheng/deberta-v3-base-absa-v1.1"
)

print("Models loaded successfully!")


# ---------------------------------------------------------
# 2. SUBJECT EXTRACTION
# ---------------------------------------------------------

def get_subject(predicate):
    """
    Find the grammatical subject of a predicate.
    For coordinated predicates, follow the governing predicate.
    """

    for child in predicate.children:
        if child.dep_ in ("nsubj", "nsubjpass"):
            return child

    if predicate.dep_ == "conj" and predicate.head != predicate:
        return get_subject(predicate.head)

    return None


# ---------------------------------------------------------
# 3. ASPECT EXTRACTION
# ---------------------------------------------------------

def get_noun_phrase(subject, noun_chunks, exclude_token=None):

    for chunk in noun_chunks:

        if chunk.root == subject:

            words = [
                token.text
                for token in chunk
                if token != exclude_token
            ]

            phrase = " ".join(words).strip()

            return phrase if phrase else subject.text

    return subject.text


def get_aspect_from_amod(token, noun_chunks):

    excluded = {token}

    for child in token.children:

        if child.dep_ == "cc":
            excluded.add(child)

        if child.dep_ == "conj" and child.pos_ in ("ADJ", "ADV"):
            excluded.update(child.subtree)

    for chunk in noun_chunks:

        if chunk.root == token.head:

            words = [
                item.text
                for item in chunk
                if item not in excluded
            ]

            phrase = " ".join(words).strip()

            return phrase if phrase else token.head.text

    return token.head.text


# ---------------------------------------------------------
# 4. OPINION EXTRACTION
# ---------------------------------------------------------

def get_opinion_phrase(token):

    modifiers = [
        child
        for child in token.children
        if child.dep_ in ("advmod", "neg", "preconj")
    ]

    words = sorted(
        modifiers + [token],
        key=lambda item: item.i
    )

    return " ".join(word.text for word in words)



def get_neither_nor_opinion(token):
    """
    Combine coordinated adjectives in a neither/nor construction
    into one complete opinion phrase.
    """

    neither = [
        child for child in token.children
        if child.dep_ == "preconj" and child.lower_ == "neither"
    ]

    coordinated = [
        child for child in token.children
        if child.dep_ == "conj" and child.pos_ == "ADJ"
    ]

    if not neither or not coordinated:
        return None

    opinion_tokens = [token] + neither

    # "nor" is attached to the first adjective (token),
    # not to the coordinated adjective.
    opinion_tokens.extend(
        child for child in token.children
        if child.dep_ == "cc" and child.lower_ == "nor"
    )

    opinion_tokens.extend(coordinated)

    opinion_tokens = sorted(
        opinion_tokens,
        key=lambda item: item.i
    )

    return " ".join(item.text for item in opinion_tokens)

# ---------------------------------------------------------
# 5. EVIDENCE CONSTRUCTION
# ---------------------------------------------------------

def build_predicate_evidence(predicate, subject):
    """
    Construct clause-specific evidence.

    Preserve relevant auxiliaries, negation and modifiers.
    Exclude unrelated coordinated opinions while preserving
    neither/nor constructions.
    """

    selected_tokens = set(subject.subtree)
    predicate_tokens = set(predicate.subtree)

    # 1. Root predicate: exclude separate coordinated clauses.
    if predicate.dep_ == "ROOT":
        for child in predicate.children:
            if child.dep_ == "conj":
                predicate_tokens.difference_update(child.subtree)
            elif child.dep_ == "cc":
                predicate_tokens.discard(child)

    # 2. Adjectival complement: exclude coordinated opinions,
    # except when the construction is neither/nor.
    if predicate.dep_ == "acomp":
        has_neither = any(
            child.dep_ == "preconj" and child.lower_ == "neither"
            for child in predicate.children
        )

        if not has_neither:
            for child in predicate.children:
                if child.dep_ == "conj":
                    predicate_tokens.difference_update(child.subtree)
                elif child.dep_ == "cc":
                    predicate_tokens.discard(child)

    selected_tokens.update(predicate_tokens)

    # 3. Coordinated predicates.
    if predicate.dep_ == "conj":

        # Example: "were exciting, but unnecessarily long".
        if predicate.pos_ == "ADV" and predicate.head.pos_ == "AUX":
            selected_tokens.add(predicate.head)

        # Preserve the shared auxiliary for coordinated predicates.
        if predicate.head.pos_ in ("ADJ", "VERB"):
            governing_predicate = predicate.head
            if governing_predicate.head.pos_ == "AUX":
                selected_tokens.add(governing_predicate.head)

        # Preserve the complete neither/nor construction.
        has_neither = any(
            child.dep_ == "preconj" and child.lower_ == "neither"
            for child in predicate.head.children
        )
        if has_neither:
            selected_tokens.update(predicate.head.subtree)

    # 4. Non-coordinated predicate governed by an auxiliary.
    elif predicate.head.pos_ == "AUX":
        selected_tokens.add(predicate.head)

        for child in predicate.head.children:
            if child.dep_ in ("neg", "advmod"):
                selected_tokens.add(child)

    # 5. Sort tokens and construct the evidence span.
    evidence_tokens = sorted(selected_tokens, key=lambda token: token.i)

    return " ".join(
        token.text
        for token in evidence_tokens
        if (
            not token.is_punct
            and (token.dep_ != "cc" or token.lower_ == "nor")
        )
    )


# ---------------------------------------------------------
# 6. DEPENDENCY DIAGNOSTICS
# ---------------------------------------------------------

def print_dependency_structure(doc):

    print("\nDEPENDENCY STRUCTURE")
    print("-" * 85)

    print(
        f"{'TOKEN':<18}"
        f"{'POS':<12}"
        f"{'DEPENDENCY':<15}"
        f"{'HEAD':<18}"
    )

    print("-" * 85)

    for token in doc:

        print(
            f"{token.text:<18}"
            f"{token.pos_:<12}"
            f"{token.dep_:<15}"
            f"{token.head.text:<18}"
        )

    print("-" * 85)


# ---------------------------------------------------------
# 7. ABSA EXTRACTION
# ---------------------------------------------------------

def extract_aspect_opinion_pairs(doc):

    pairs = []
    noun_chunks = list(doc.noun_chunks)

    structural_descriptors = {"sound", "visual"}

    print_dependency_structure(doc)

    for token in doc:

        aspect = None
        opinion = None
        evidence = token.sent.text.strip()

        # RULE 1: Adjectival complement
        # Example: The plot was predictable.

        if token.dep_ == "acomp":

            subject = get_subject(token.head)

            if subject is not None:

                aspect = get_noun_phrase(
                    subject,
                    noun_chunks
                )

                opinion = (
                    get_neither_nor_opinion(token)
                    or get_opinion_phrase(token)
                )

                evidence = build_predicate_evidence(
                    token,
                    subject
                )

        # RULE 2: Adjective modifying a noun
        # Example: The predictable screenplay.

        elif token.dep_ == "amod":

            if (
                token.head.pos_ == "NOUN"
                and token.lower_ not in structural_descriptors
            ):

                aspect = get_aspect_from_amod(
                    token,
                    noun_chunks
                )

                opinion = get_opinion_phrase(token)

                evidence = token.sent.text.strip()

        # RULE 3: Coordinated predicates
        #
        # Supports:
        # - Coordinated adjectives
        # - Coordinated adverbs
        # - Coordinated verbs
        #
        # Example:
        # The soundtrack was excellent,
        # but some sound effects were irritating.

        elif token.dep_ == "conj" and token.pos_ in (
            "ADJ", "ADV", "VERB"
        ):

            head = token.head

            if head.pos_ in ("ADJ", "ADV"):

                # Coordinated adjective attached to an amod.
                if head.dep_ == "amod":

                    aspect = get_aspect_from_amod(
                        head,
                        noun_chunks
                    )

                    opinion = get_opinion_phrase(token)

                    evidence = token.sent.text.strip()

                # Coordinated adjective attached to an acomp.
                elif head.dep_ == "acomp":

                    has_neither = any(
                        child.dep_ == "preconj" and child.lower_ == "neither"
                        for child in head.children
                    )

                    # The complete neither/nor opinion is extracted
                    # by RULE 1. Avoid a second, incomplete pair here.
                    if not has_neither:

                        subject = get_subject(head.head)

                        if subject is not None:

                            aspect = get_noun_phrase(
                                subject,
                                noun_chunks
                            )

                            opinion = get_opinion_phrase(token)

                            evidence = build_predicate_evidence(
                                token,
                                subject
                            )

            else:

                # Handles coordinated verbs and other predicates.
                subject = get_subject(token)

                if subject is not None:

                    has_auxiliary = any(
                        child.dep_ in ("aux", "auxpass")
                        for child in token.children
                    )

                    valid_predicate = (
                        token.pos_ in ("ADJ", "ADV")
                        or (
                            token.pos_ == "VERB"
                            and has_auxiliary
                        )
                    )

                    if (
                        valid_predicate
                        and subject.pos_ in ("NOUN", "PROPN")
                    ):

                        aspect = get_noun_phrase(
                            subject,
                            noun_chunks
                        )

                        opinion = get_opinion_phrase(token)

                        evidence = build_predicate_evidence(
                            token,
                            subject
                        )

        # RULE 4: Root verb with auxiliary
        # Example: Some sound effects were irritating.

        elif token.dep_ == "ROOT" and token.pos_ == "VERB":

            subject = get_subject(token)

            has_auxiliary = any(
                child.dep_ in ("aux", "auxpass")
                for child in token.children
            )

            if (
                subject is not None
                and subject.pos_ in ("NOUN", "PROPN")
                and has_auxiliary
            ):

                aspect = get_noun_phrase(
                    subject,
                    noun_chunks
                )

                opinion = get_opinion_phrase(token)

                evidence = build_predicate_evidence(
                    token,
                    subject
                )

        # STORE EXTRACTED PAIRS

        if aspect and opinion:

            pairs.append({
                "aspect": aspect,
                "opinion": opinion,
                "evidence": evidence,
                "sentence": token.sent.text.strip()
            })

    # REMOVE EXACT DUPLICATES

    unique_pairs = []
    seen = set()

    for pair in pairs:

        key = (
            pair["aspect"].lower(),
            pair["opinion"].lower(),
            pair["evidence"].lower()
        )

        if key not in seen:

            seen.add(key)
            unique_pairs.append(pair)

    return unique_pairs


# ---------------------------------------------------------
# 8. SENTIMENT CLASSIFICATION
# ---------------------------------------------------------

def classify_aspect_sentiment(evidence, aspect):

    result = classifier(
        evidence,
        text_pair=aspect
    )[0]

    return {
        "sentiment": result["label"],
        "confidence": result["score"]
    }


# ---------------------------------------------------------
# 9. REVIEW ANALYSIS
# ---------------------------------------------------------

def analyse_review(review):

    doc = nlp(review)

    pairs = extract_aspect_opinion_pairs(doc)

    results = []

    for pair in pairs:

        sentiment_result = classify_aspect_sentiment(
            pair["evidence"],
            pair["aspect"]
        )

        results.append({
            **pair,
            **sentiment_result
        })

    return results


# ---------------------------------------------------------
# 10. TEST REVIEWS - FULL REGRESSION SUITE
# ---------------------------------------------------------

reviews = [

    # 1. Coordinated opinions - Action
    "The action sequences were exciting, but unnecessarily long.",

    # 2. Coordinated opinions - Cinematography
    "The cinematography was beautiful, but the lighting was too dark.",

    # 3. Subordinate clause - Acting and character development
    "The acting was phenomenal, although the character development was weak.",

    # 4. Coordinated clauses - Soundtrack and sound effects
    "The soundtrack was excellent, but some sound effects were irritating.",

    # 5. Coordinated opinions - Suspense and screenplay
    "The suspense was brilliant, but the screenplay was predictable.",

    # 6. Simple negative aspect
    "Some sound effects were irritating.",

    # 7. Intensified negative opinion
    "The sound effects were extremely irritating.",

    # 8. Adjective modifying an aspect
    "The irritating sound effects ruined the experience.",

    # 9. Negated opinion
    "The dialogue was not engaging.",

    # 10. Negation and coordinated aspects
    "The music was not distracting, and the background score was beautiful.",

    # 11. Predictability and positive performance
    "The plot was predictable, but the performances were outstanding.",

    # 12. Coordinated adjectives
    "The visual effects were stunning, but inconsistent.",

    # 13. Multiple negative opinions
    "The editing was choppy, and the pacing was painfully slow.",

    # 14. Coordinated positive opinions
    "The lead actor was convincing, and the performance was emotionally powerful.",

    # 15. Coordinated subjects and predicates
    "The characters were poorly written, but the cinematography was breathtaking.",

    # 16. Negation with neither/nor
    "The story was neither original nor interesting."

]


# ---------------------------------------------------------
# 11. RUN TESTS
# ---------------------------------------------------------

if __name__ == "__main__":

    for index, review in enumerate(reviews, start=1):

        print("\n" + "=" * 85)
        print(f"REVIEW {index}: {review}")
        print("=" * 85)

        results = analyse_review(review)

        if not results:
            print("\nNo aspect-opinion pairs extracted.")
            continue

        print("\nEXTRACTED ASPECT-OPINION PAIRS")
        print("-" * 85)

        for pair_index, result in enumerate(results, start=1):

            print(f"\nASPECT {pair_index}")
            print("-" * 55)

            print("Aspect:", result["aspect"])
            print("Opinion:", result["opinion"])
            print("Evidence:", result["evidence"])
            print("Sentiment:", result["sentiment"])
            print(
                "Confidence:",
                f"{result['confidence']:.4f}"
            )

    print("\n" + "=" * 85)
    print("ABSA COORDINATED CLAUSE DIAGNOSTICS FINISHED")
    print("No preference profile was modified.")
    print("=" * 85)