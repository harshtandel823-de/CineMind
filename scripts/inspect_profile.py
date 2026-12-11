
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PROFILE_DIR = (
    ROOT / "data" / "movies" / "processed" / "user_profiles"
)


def main():

    user_id = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "cinemind_app_demo"
    )

    if not user_id or Path(user_id).name != user_id:
        raise ValueError("Invalid user ID.")

    profile_path = PROFILE_DIR / f"{user_id}_v2.json"

    if not profile_path.exists():
        raise FileNotFoundError(profile_path)

    with open(profile_path, "r", encoding="utf-8") as file:
        profile = json.load(file)

    print("=" * 65)
    print("CINEMIND PROFILE INSPECTION")
    print("=" * 65)

    print(f"\nUser ID: {user_id}")
    print(f"Schema version: {profile.get('schema_version')}")

    # Legacy preferences
    print("\n1. LEGACY PREFERENCES")
    print("-" * 65)

    for aspect, details in profile.get(
        "legacy_preferences", {}
    ).items():

        print(
            f"{aspect:<25} "
            f"positive={details.get('positive', 0)} "
            f"negative={details.get('negative', 0)}"
        )

    # Specific preferences
    print("\n2. SPECIFIC PREFERENCES")
    print("-" * 65)

    specific = profile.get("specific_preferences", {})

    for key, details in specific.items():

        print(f"\nKey: {key}")
        print(f"  Characteristic: {details.get('characteristic')}")
        print(f"  Category: {details.get('category')}")
        print(f"  Positive: {details.get('positive', 0)}")
        print(f"  Negative: {details.get('negative', 0)}")

        evidence = details.get("evidence", [])

        print(f"  Evidence records: {len(evidence)}")

    # Processed reviews
    print("\n3. PROCESSED REVIEWS")
    print("-" * 65)

    processed = profile.get("processed_reviews", [])

    if isinstance(processed, (list, dict, set)):
        print(f"Processed review count: {len(processed)}")
    else:
        print(f"Processed reviews field type: {type(processed).__name__}")

    # Other top-level fields
    print("\n4. PROFILE METADATA")
    print("-" * 65)

    known_fields = {
        "schema_version",
        "legacy_preferences",
        "specific_preferences",
        "processed_reviews",
    }

    for key, value in profile.items():

        if key not in known_fields:
            print(f"{key}: {type(value).__name__}")

    print("\nInspection completed. No files were modified.")


if __name__ == "__main__":
    main()
