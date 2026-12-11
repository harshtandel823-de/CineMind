
"""Read-only evaluation of CineMind genre stance."""

import hashlib
import logging
import sys
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(ROOT / "src" / "recommendation")
)

import v2_personalized_recommender as v2
import genre_stance as gs


# ============================================================
# CONFIGURATION
# ============================================================

logging.getLogger().setLevel(logging.WARNING)

user_id = (
    sys.argv[1]
    if len(sys.argv) > 1
    else "cinemind_app_demo"
)

TOP = 100

PRIOR_HASH = (
    "8AB5D2E377E5D493B82D9ACCD2C027A9DFBE3E66E1D7AABC8BC119C9517BF7EF"
)

PRIOR_TOP10 = [
    "My Week with Marilyn",
    "Circle",
    "[REC]",
    "Extreme Ops",
    "Supporting Characters",
    "Book of Shadows: Blair Witch 2",
    "Water for Elephants",
    "Shadow of the Vampire",
    "Scream",
    "Tootsie",
]

failures = 0


# ============================================================
# CHECK HELPER
# ============================================================

def check(name, condition):

    global failures

    print(
        ("PASS: " if condition else "FAIL: ")
        + name
    )

    if not condition:
        failures += 1


# ============================================================
# LOAD PROFILE AND DATA
# ============================================================

profile_path = (
    v2.PROFILE_DIR / f"{user_id}_v2.json"
)

hash_before = hashlib.sha256(
    profile_path.read_bytes()
).hexdigest().upper()

movies, features, plot, meta = v2.load_movie_data()

profile = v2.load_user_profile(user_id)

model = SentenceTransformer(v2.MODEL_NAME)

adjustment, report = gs.compute_genre_signal(
    profile,
    features
)


# ============================================================
# DISPLAY CATEGORY STANCES
# ============================================================

print("\n1. CATEGORY STANCES")
print("-" * 70)

for category, info in sorted(
    report["stances"].items()
):

    print(
        f"{category:<18}"
        f"pos={info['positive']:.1f} "
        f"neg={info['negative']:.1f} "
        f"n={info['n']:.1f} "
        f"raw={info['raw']:+.3f} "
        f"stance={info['stance']:+.3f}"
    )


print("\nGenre signals applied:")

if not report["applied"]:
    print("  none")

for item in report["applied"]:

    print(
        f"  {item['category']} -> "
        f"genres {item['genres']}: "
        f"stance {item['stance']:+.3f}, "
        f"adjustment {item['adjustment_z']:+.3f} sd, "
        f"{item['movies_affected']} movies affected"
    )


# ============================================================
# GENERATE RECOMMENDATIONS
# ============================================================

def run(adjustment_z):

    return v2.generate_recommendations(
        movies,
        features,
        plot,
        meta,
        profile,
        model,
        top_n=TOP,
        score_adjustment_z=adjustment_z
    )


base = run(None)

zero = run(
    np.zeros(len(movies))
)

soft = run(adjustment)


# ============================================================
# GENRE HELPERS
# ============================================================

def genres_of(index):

    return {
        str(g).lower()
        for g in v2.parse_json_list(
            features.iloc[index]["genres"]
        )
    }


def action_count(results, k):

    return sum(
        "action" in genres_of(index)
        for index in results.index[:k]
    )


# ============================================================
# REGRESSION CHECKS
# ============================================================

print("\n2. REGRESSION CHECKS")
print("-" * 70)

check(
    "no adjustment equals zero adjustment (titles and scores)",
    base["title"].tolist() == zero["title"].tolist()
    and np.allclose(
        base["recommendation_score"],
        zero["recommendation_score"]
    )
)

check(
    "without adjustment semantic_score equals recommendation_score",
    np.allclose(
        base["semantic_score"],
        base["recommendation_score"]
    )
)

if hash_before == PRIOR_HASH:

    check(
        "baseline top 10 equals the Step 7 list",
        base["title"].tolist()[:10] == PRIOR_TOP10
    )

else:

    print(
        "SKIP: profile changed since Step 7; "
        "prior top-10 comparison skipped."
    )


# ============================================================
# ACTION SHARE COMPARISON
# ============================================================

print("\n3. ACTION SHARE IN THE RANKING")
print("-" * 70)

print(
    f"{'':<22}"
    f"{'top 10':>8}"
    f"{'top 50':>8}"
    f"{'top 100':>9}"
)

for label, results in (
    ("baseline", base),
    ("with genre stance", soft)
):

    print(
        f"{label:<22}"
        f"{action_count(results, 10):>8}"
        f"{action_count(results, 50):>8}"
        f"{action_count(results, 100):>9}"
    )


# ============================================================
# ADJUSTED TOP 10
# ============================================================

print("\nTop 10 with genre stance:")

for rank, (index, row) in enumerate(
    soft.head(10).iterrows(),
    1
):

    print(
        f"{rank:>3}. "
        f"{row['title']:<40} "
        f"[{', '.join(sorted(genres_of(index)))}] "
        f"adjustment={row['score_adjustment']:+.4f}"
    )


base_titles = set(
    base["title"].head(10)
)

soft_titles = set(
    soft["title"].head(10)
)

print(
    "\nLeft the top 10:",
    sorted(base_titles - soft_titles) or "none"
)

print(
    "Entered the top 10:",
    sorted(soft_titles - base_titles) or "none"
)


# ============================================================
# BASELINE ACTION MOVIE RANKS
# ============================================================

soft_rank = {
    index: rank
    for rank, index in enumerate(soft.index, 1)
}

print("\nBaseline top-10 action movies:")

for rank, index in enumerate(
    base.index[:10],
    1
):

    if "action" in genres_of(index):

        print(
            f"  {base.loc[index, 'title']}: "
            f"baseline rank {rank} -> "
            f"{soft_rank.get(index, f'>{TOP}')}"
        )


# ============================================================
# HARD EXCLUSION CONSEQUENCES
# ============================================================

print(
    "\n4. CONSEQUENCES OF A HARD ACTION EXCLUSION "
    "(not implemented)"
)

print("-" * 70)

valid = (
    movies["overview"]
    .astype(str)
    .str.strip()
    .ne("")
    .to_numpy()
)

action_mask = np.array([
    "action" in genres_of(i)
    for i in range(len(movies))
])

print(
    f"Catalogue movies tagged action: "
    f"{int(action_mask.sum())} "
    f"({action_mask.mean():.1%}); "
    f"with an overview: "
    f"{int((action_mask & valid).sum())}"
)

print(
    f"Action movies in the baseline top 100: "
    f"{action_count(base, TOP)}"
)

print(
    "Stated likes that a hard exclusion would contradict: "
    "'exciting action sequences'"
)


# ============================================================
# VERIFY PROFILE WAS NOT MODIFIED
# ============================================================

hash_after = hashlib.sha256(
    profile_path.read_bytes()
).hexdigest().upper()

check(
    "profile file unchanged by this script",
    hash_before == hash_after
)


# ============================================================
# FINAL RESULT
# ============================================================

print(
    "\nRESULT:",
    "ALL CHECKS PASSED"
    if failures == 0
    else "FAILURES FOUND"
)

sys.exit(
    1 if failures else 0
)
