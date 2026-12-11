
from collections import defaultdict
import json
from pathlib import Path

from aspect_taxonomy import normalize_aspect


# --------------------------------------------------
# 1. USER PREFERENCE STORAGE
# --------------------------------------------------

PROFILE_DIR = Path("data/movies/processed/user_profiles")

PROFILE_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# --------------------------------------------------
# 2. CREATE EMPTY PROFILE
# --------------------------------------------------

def create_profile():

    return {
        "preferences": {}
    }


# --------------------------------------------------
# 3. ADD ASPECT SENTIMENT
# --------------------------------------------------

def add_aspect_sentiment(profile, aspect, sentiment):

    result = normalize_aspect(aspect)

    category = result["normalized_aspect"]

    if not category:
        return

    sentiment = sentiment.lower()

    if sentiment not in ["positive", "negative", "neutral"]:
        raise ValueError("Invalid sentiment label")

    if category not in profile["preferences"]:

        profile["preferences"][category] = {
            "positive": 0,
            "negative": 0,
            "neutral": 0,
            "score": 0.0
        }

    preference = profile["preferences"][category]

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


# --------------------------------------------------
# 4. SAVE USER PROFILE
# --------------------------------------------------

def save_profile(user_id, profile):

    file_path = PROFILE_DIR / f"{user_id}.json"

    with open(file_path, "w", encoding="utf-8") as file:

        json.dump(
            profile,
            file,
            indent=4,
            ensure_ascii=False
        )


# --------------------------------------------------
# 5. LOAD USER PROFILE
# --------------------------------------------------

def load_profile(user_id):

    file_path = PROFILE_DIR / f"{user_id}.json"

    if not file_path.exists():
        return create_profile()

    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


# --------------------------------------------------
# 6. DISPLAY USER PROFILE
# --------------------------------------------------

def display_profile(profile):

    print("\nCINEMIND USER PREFERENCE PROFILE")
    print("=" * 75)

    if not profile["preferences"]:
        print("No preferences recorded.")
        return

    for aspect, details in profile["preferences"].items():

        print(
            f"{aspect:<20} | "
            f"Positive: {details['positive']} | "
            f"Negative: {details['negative']} | "
            f"Neutral: {details['neutral']} | "
            f"Score: {details['score']:+.3f}"
        )


# --------------------------------------------------
# 7. TEST
# --------------------------------------------------

if __name__ == "__main__":
    USER_ID = "test_user_001"

    # Load existing profile instead of creating a new one
    profile = load_profile(USER_ID)

    # Simulate a new movie review
    new_opinions = [
        ("suspense", "positive"),
        ("action sequences", "negative"),
        ("acting", "positive"),
        ("plot", "negative"),
        ("visual effects", "positive"),
    ]

    # Update existing preferences
    for aspect, sentiment in new_opinions:
        add_aspect_sentiment(profile, aspect, sentiment)

    # Display and save updated profile
    display_profile(profile)
    save_profile(USER_ID, profile)

    print("\nProfile updated successfully!")
    print(PROFILE_DIR / f"{USER_ID}.json")