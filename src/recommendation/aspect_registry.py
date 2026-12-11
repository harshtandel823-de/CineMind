
import json
from pathlib import Path

from aspect_taxonomy import normalize_aspect


# --------------------------------------------------
# 1. REGISTRY STORAGE
# --------------------------------------------------

REGISTRY_PATH = Path(
    "data/movies/processed/aspect_registry.json"
)

REGISTRY_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)


# --------------------------------------------------
# 2. LOAD EXISTING REGISTRY
# --------------------------------------------------

def load_registry():

    if not REGISTRY_PATH.exists():
        return {}

    with open(REGISTRY_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


# --------------------------------------------------
# 3. SAVE REGISTRY
# --------------------------------------------------

def save_registry(registry):

    with open(REGISTRY_PATH, "w", encoding="utf-8") as file:
        json.dump(
            registry,
            file,
            indent=4,
            ensure_ascii=False
        )


# --------------------------------------------------
# 4. REGISTER AN ASPECT
# --------------------------------------------------

def register_aspect(aspect):

    result = normalize_aspect(aspect)

    normalized = result["normalized_aspect"]

    if not normalized:
        return result

    registry = load_registry()

    if normalized not in registry:

        registry[normalized] = {
            "category": result["category"],
            "frequency": 0,
            "original_forms": []
        }

    registry[normalized]["frequency"] += 1

    original = result["original_aspect"]

    if original not in registry[normalized]["original_forms"]:
        registry[normalized]["original_forms"].append(original)

    save_registry(registry)

    return result


# --------------------------------------------------
# 5. DISPLAY REGISTRY
# --------------------------------------------------

def display_registry():

    registry = load_registry()

    print("\nCINEMIND DYNAMIC ASPECT REGISTRY")
    print("=" * 70)

    if not registry:
        print("Registry is empty.")
        return

    for aspect, details in registry.items():

        print(
            f"{aspect:<25} | "
            f"Category: {details['category']:<15} | "
            f"Frequency: {details['frequency']}"
        )


# --------------------------------------------------
# 6. TEST
# --------------------------------------------------

if __name__ == "__main__":

    sample_aspects = [
        "Visual effects",
        "World building",
        "Emotional depth",
        "Visual effects",
        "Costume design",
        "World building",
        "Sound design",
        "Visual effects"
    ]

    for aspect in sample_aspects:
        register_aspect(aspect)

    display_registry()

    print("\nRegistry saved to:")
    print(REGISTRY_PATH.resolve())
