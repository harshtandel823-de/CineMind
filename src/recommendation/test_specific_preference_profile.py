from specific_preference_profile import (
    load_extended_profile,
    add_specific_preference,
    display_extended_profile
)


def main():
    print("\nCINEMIND - SPECIFIC PREFERENCE TEST")
    print("=" * 60)

    # Load existing profile without modifying the saved profile
    profile = load_extended_profile("test_user_001")

    # Synthetic test examples only
    test_preferences = [
        ("action", "unnecessarily long action sequences", "negative"),
        ("action", "well choreographed action sequences", "positive"),
        ("story", "predictable screenplay", "negative"),
    ]

    print("\nAdding synthetic test preferences...")

    for category, characteristic, sentiment in test_preferences:
        add_specific_preference(
            profile,
            category,
            characteristic,
            sentiment
        )

        print(f"Added: {characteristic} -> {sentiment}")

    print("\nDisplaying updated in-memory profile...")
    display_extended_profile(profile)

    print("\n" + "=" * 60)
    print("SPECIFIC PREFERENCE TEST COMPLETED")
    print("No profile was saved or modified.")


if __name__ == "__main__":
    main()