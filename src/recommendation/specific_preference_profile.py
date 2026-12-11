
import json
from pathlib import Path


# ==================================================
# CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parents[2]

PROFILE_DIR = (
    BASE_DIR
    / "data"
    / "movies"
    / "processed"
    / "user_profiles"
)

LEGACY_PROFILE_DIR = PROFILE_DIR


# ==================================================
# CREATE EXTENDED PROFILE
# ==================================================

def create_extended_profile(legacy_profile=None):

    if legacy_profile is None:
        legacy_profile = {"preferences": {}}

    return {
        "schema_version": 2,

        # Preserve the original broad preference counts.
        "legacy_preferences": legacy_profile.get(
            "preferences", {}
        ),

        # Store specific characteristics independently.
        "specific_preferences": {}
    }


# ==================================================
# CREATE SPECIFIC PREFERENCE KEY
# ==================================================

def create_preference_key(category, characteristic):

    category = category.strip().lower()

    characteristic = " ".join(
        characteristic.strip().lower().split()
    )

    if not category or not characteristic:
        raise ValueError(
            "Category and characteristic cannot be empty."
        )

    return f"{category}|{characteristic}"


# ==================================================
# ADD SPECIFIC PREFERENCE
# ==================================================

def add_specific_preference(
    profile,
    category,
    characteristic,
    sentiment
):

    sentiment = sentiment.strip().lower()

    valid_sentiments = [
        "positive",
        "negative",
        "neutral"
    ]

    if sentiment not in valid_sentiments:
        raise ValueError("Invalid sentiment label.")

    key = create_preference_key(
        category,
        characteristic
    )

    preferences = profile["specific_preferences"]

    if key not in preferences:

        preferences[key] = {
            "category": category.strip().lower(),
            "characteristic": " ".join(
                characteristic.strip().lower().split()
            ),
            "positive": 0,
            "negative": 0,
            "neutral": 0,
            "score": 0.0
        }

    preference = preferences[key]

    preference[sentiment] += 1

    total = (
        preference["positive"]
        + preference["negative"]
    )

    if total == 0:
        preference["score"] = 0.0

    else:
        preference["score"] = round(
            (
                preference["positive"]
                - preference["negative"]
            ) / total,
            3
        )


# ==================================================
# LOAD EXTENDED PROFILE
# ==================================================

def load_extended_profile(user_id):

    extended_path = (
        PROFILE_DIR / f"{user_id}_v2.json"
    )

    legacy_path = (
        LEGACY_PROFILE_DIR / f"{user_id}.json"
    )

    # Load an existing extended profile first.
    if extended_path.exists():

        with open(
            extended_path,
            "r",
            encoding="utf-8"
        ) as file:

            return json.load(file)

    # Otherwise, copy the legacy profile into memory.
    if legacy_path.exists():

        with open(
            legacy_path,
            "r",
            encoding="utf-8"
        ) as file:

            legacy_profile = json.load(file)

    else:

        legacy_profile = {"preferences": {}}

    return create_extended_profile(legacy_profile)


# ==================================================
# SAVE EXTENDED PROFILE
# ==================================================

def save_extended_profile(user_id, profile):

    if not user_id or Path(user_id).name != user_id:
        raise ValueError("Invalid user ID.")

    PROFILE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        PROFILE_DIR / f"{user_id}_v2.json"
    )

    temp_path = (
        PROFILE_DIR / f"{user_id}_v2.json.tmp"
    )

    try:

        with open(
            temp_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                profile,
                file,
                indent=4,
                ensure_ascii=False
            )

        # Replace only after the full file was written successfully.
        temp_path.replace(output_path)

    except Exception:

        if temp_path.exists():
            temp_path.unlink()

        raise

    return output_path

# ==================================================
# DISPLAY EXTENDED PROFILE
# ==================================================

def display_extended_profile(profile):

    print("\nCINEMIND EXTENDED USER PROFILE")
    print("=" * 65)

    print("\nLEGACY BROAD PREFERENCES")

    for category, details in (
        profile["legacy_preferences"].items()
    ):

        print(
            f"{category:<20} "
            f"Positive: {details['positive']} | "
            f"Negative: {details['negative']} | "
            f"Score: {details['score']:+.3f}"
        )

    print("\nSPECIFIC PREFERENCES")

    if not profile["specific_preferences"]:

        print("No specific preferences recorded.")

    else:

        for key, details in (
            profile["specific_preferences"].items()
        ):

            print(
                f"\nCategory: {details['category']}"
            )

            print(
                f"Characteristic: "
                f"{details['characteristic']}"
            )

            print(
                f"Positive: {details['positive']} | "
                f"Negative: {details['negative']} | "
                f"Neutral: {details['neutral']}"
            )

            print(
                f"Preference score: "
                f"{details['score']:+.3f}"
            )


# ==================================================
# MAIN
# ==================================================

if __name__ == "__main__":

    USER_ID = "test_user_001"

    print("\nLoading existing user profile...")

    profile = load_extended_profile(USER_ID)

    print("\nExtended profile initialized.")

    print(
        "Legacy preferences preserved:",
        len(profile["legacy_preferences"])
    )

    print(
        "Specific preferences recorded:",
        len(profile["specific_preferences"])
    )

    display_extended_profile(profile)

    print("\nNo profile has been saved or modified.")
