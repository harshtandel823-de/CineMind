
import spacy
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

nlp = spacy.load("en_core_web_sm")
analyzer = SentimentIntensityAnalyzer()

# Words that can separate contrasting opinions
CONTRAST_WORDS = {"but", "although", "however", "yet", "whereas"}


def split_clauses(sentence):

    clauses = []
    current_clause = []

    for token in sentence:

        if token.text.lower() in CONTRAST_WORDS:
            if current_clause:
                clauses.append(
                    spacy.tokens.Span(
                        sentence.doc,
                        current_clause[0].i,
                        current_clause[-1].i + 1
                    ).text
                )

            current_clause = []

        else:
            current_clause.append(token)

    if current_clause:
        clauses.append(
            spacy.tokens.Span(
                sentence.doc,
                current_clause[0].i,
                current_clause[-1].i + 1
            ).text
        )

    return clauses


def extract_aspects(review):

    doc = nlp(review)

    liked_aspects = []
    disliked_aspects = []

    for sentence in doc.sents:

        clauses = split_clauses(sentence)

        for clause in clauses:

            sentiment = analyzer.polarity_scores(
                clause
            )["compound"]

            clause_doc = nlp(clause)

            for chunk in clause_doc.noun_chunks:

                if chunk.root.pos_ not in {"NOUN", "PROPN"}:
                    continue

                aspect = " ".join(
                    token.text
                    for token in chunk
                    if token.pos_ not in {"DET", "PRON"}
                ).strip().lower()

                if not aspect or len(aspect.split()) > 4:
                    continue

                if sentiment >= 0.15:
                    if aspect not in liked_aspects:
                        liked_aspects.append(aspect)

                elif sentiment <= -0.15:
                    if aspect not in disliked_aspects:
                        disliked_aspects.append(aspect)

    return liked_aspects, disliked_aspects



if __name__ == "__main__":

    test_reviews = [
        {
            "name": "Test 1 - Mixed sentiment",
            "review": "I loved the suspense, but I hated the action sequences."
        },
        {
            "name": "Test 2 - Negation",
            "review": "The suspense was not good, and the acting was excellent."
        },
        {
            "name": "Test 3 - Same aspect, mixed opinion",
            "review": "The action was exciting but unnecessarily lengthy."
        }
    ]

    for test in test_reviews:

        print("\n" + "=" * 55)
        print(test["name"])
        print("=" * 55)

        print("\nReview:", test["review"])

        liked, disliked = extract_aspects(test["review"])

        print("\nLIKED ASPECTS:")
        for aspect in liked:
            print("-", aspect)

        print("\nDISLIKED ASPECTS:")
        for aspect in disliked:
            print("-", aspect)
