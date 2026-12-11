
import re


ASPECT_TAXONOMY = {

    "acting": [
        "acting",
        "performance",
        "performances",
        "cast performance",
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
        "camera work",
        "camera movement",
        "framing",
        "lighting",
        "shot composition",
        "visual composition",
    ],

    "visual_effects": [
        "visual effects",
        "special effects",
        "vfx",
        "cgi",
        "computer generated imagery",
    ],

    "production_design": [
        "production design",
        "set design",
        "costume design",
        "art direction",
        "set decoration",
        "world design",
    ],

    "action": [
        "action",
        "action scenes",
        "action sequences",
        "fight scenes",
        "fight sequences",
        "stunts",
        "fight choreography",
    ],

    "music": [
        "music",
        "soundtrack",
        "background music",
        "background score",
        "musical score",
        "sound score",
    ],

    "sound_design": [
        "sound design",
        "sound effects",
        "audio mixing",
        "sound mixing",
        "sound quality",
        "dialogue clarity",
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


ASPECT_LOOKUP = {}

for category, aliases in ASPECT_TAXONOMY.items():

    ASPECT_LOOKUP[category] = category

    for alias in aliases:
        ASPECT_LOOKUP[alias] = category


def clean_aspect(aspect):

    if not isinstance(aspect, str):
        return ""

    aspect = aspect.lower().strip()

    aspect = re.sub(
        r"^[^\w]+|[^\w]+$",
        "",
        aspect
    )

    aspect = re.sub(r"\s+", " ", aspect)

    return aspect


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

    return {
        "original_aspect": aspect,
        "normalized_aspect": cleaned,
        "category": "dynamic",
        "is_new_aspect": True,
    }


if __name__ == "__main__":

    test_aspects = [
        "Acting",
        "Performances",
        "Screenplay",
        "Background music",
        "Camera work",
        "Lighting",
        "Visual effects",
        "CGI",
        "Production design",
        "Sound effects",
        "Action sequences",
        "Visuals",
        "World building",
        "Emotional depth",
    ]

    print("\nCINEMIND - TAXONOMY V2 TEST")
    print("=" * 75)

    for aspect in test_aspects:

        result = normalize_aspect(aspect)

        print(
            f"{aspect:<25} -> "
            f"{result['normalized_aspect']:<22} | "
            f"Category: {result['category']}"
        )
