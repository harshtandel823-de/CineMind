
import re


# --------------------------------------------------
# 1. CANONICAL ASPECT CATEGORIES
# --------------------------------------------------

ASPECT_TAXONOMY = {
    "acting": [
        "acting",
        "performance",
        "performances",
        "cast performance",
        "cast performances",
        "acting quality",
        "character portrayal",
    ],

    "story": [
        "story",
        "plot",
        "screenplay",
        "narrative",
        "storyline",
        "writing",
        "script",
        "story development",
    ],

    "direction": [
        "direction",
        "directing",
        "filmmaking",
        "director's vision",
    ],

    "cinematography": [
        "cinematography",
        "visuals",
        "visual quality",
        "camera work",
        "camera movement",
        "framing",
        "visual presentation",
    ],

    "action": [
        "action",
        "action scenes",
        "action sequences",
        "fight scenes",
        "fight sequences",
        "stunts",
        "choreography",
    ],

    "music": [
        "music",
        "soundtrack",
        "background music",
        "background score",
        "musical score",
        "sound score",
    ],

    "suspense": [
        "suspense",
        "tension",
        "thrill",
        "thriller elements",
        "mystery",
    ],

    "characters": [
        "characters",
        "character development",
        "characterization",
        "character depth",
        "character arcs",
    ],

    "pacing": [
        "pacing",
        "movie pace",
        "film pace",
        "editing",
        "runtime",
        "movie length",
        "film length",
    ],

    "comedy": [
        "comedy",
        "humour",
        "humor",
        "funny scenes",
        "comic scenes",
        "comic timing",
    ],
}


# --------------------------------------------------
# 2. BUILD REVERSE LOOKUP DICTIONARY
# --------------------------------------------------

ASPECT_LOOKUP = {}

for category, aliases in ASPECT_TAXONOMY.items():

    for alias in aliases:

        ASPECT_LOOKUP[alias] = category

    # The canonical category maps to itself.
    ASPECT_LOOKUP[category] = category


# --------------------------------------------------
# 3. CLEAN EXTRACTED ASPECTS
# --------------------------------------------------

def clean_aspect(aspect):

    aspect = aspect.lower().strip()

    # Remove punctuation around the extracted phrase.
    aspect = re.sub(r"^[^\w]+|[^\w]+$", "", aspect)

    # Normalize repeated whitespace.
    aspect = re.sub(r"\s+", " ", aspect)

    return aspect


# --------------------------------------------------
# 4. MAP ASPECT TO CANONICAL OR DYNAMIC CATEGORY
# --------------------------------------------------

def normalize_aspect(aspect):

    cleaned = clean_aspect(aspect)

    if not cleaned:
        return {
            "original_aspect": aspect,
            "normalized_aspect": "",
            "category": "unmapped",
            "is_new_aspect": False,
        }

    category = ASPECT_LOOKUP.get(cleaned)

    if category:

        return {
            "original_aspect": aspect,
            "normalized_aspect": category,
            "category": category,
            "is_new_aspect": False,
        }

    # Preserve aspects that do not fit existing categories.
    # Do not force unknown aspects into an incorrect category.

    return {
        "original_aspect": aspect,
        "normalized_aspect": cleaned,
        "category": "dynamic",
        "is_new_aspect": True,
    }


# --------------------------------------------------
# 5. QUICK TEST
# --------------------------------------------------

if __name__ == "__main__":

    test_aspects = [
        "Acting",
        "Performances",
        "Screenplay",
        "Background music",
        "Camera work",
        "Character development",
        "Action sequences",
        "Visual effects",
        "World building",
        "Emotional depth",
    ]

    print("\nCINEMIND ASPECT TAXONOMY TEST")
    print("=" * 70)

    for aspect in test_aspects:

        result = normalize_aspect(aspect)

        print(
            f"{aspect:<25} -> "
            f"{result['normalized_aspect']:<20} | "
            f"Category: {result['category']}"
        )