
"""
Snapshot and compare top-10 recommendations.

Usage:
  python scripts/snapshot_recommendations.py snapshot <user_id> <label>
  python scripts/snapshot_recommendations.py compare <label_a> <label_b>
"""

import hashlib
import json
import logging
import re
import sys
from pathlib import Path

from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "recommendation"))

import v2_personalized_recommender as v2
import genre_stance as gs

logging.getLogger().setLevel(logging.WARNING)

SNAP_DIR = ROOT / "data" / "movies" / "processed" / "snapshots"
TOP = 10
LABEL_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,40}$")


def snapshot(user_id, label):
    if not LABEL_PATTERN.fullmatch(user_id):
        sys.exit("Invalid user ID.")

    if not LABEL_PATTERN.fullmatch(label):
        sys.exit("Invalid label.")

    profile_path = v2.PROFILE_DIR / f"{user_id}_v2.json"

    if not profile_path.exists():
        sys.exit(f"Profile not found: {profile_path}")

    profile_hash = hashlib.sha256(
        profile_path.read_bytes()
    ).hexdigest().upper()

    movies, features, plot, meta = v2.load_movie_data()
    profile = v2.load_user_profile(user_id)
    model = SentenceTransformer(v2.MODEL_NAME)

    adjustment, _ = gs.compute_genre_signal(profile, features)

    def rows(adj):
        results = v2.generate_recommendations(
            movies,
            features,
            plot,
            meta,
            profile,
            model,
            top_n=TOP,
            score_adjustment_z=adj,
        )

        return [
            {
                "title": row["title"],
                "score": round(
                    float(row["recommendation_score"]), 4
                ),
                "genres": [
                    str(g).lower()
                    for g in v2.parse_json_list(
                        features.iloc[index]["genres"]
                    )
                ],
            }
            for index, row in results.iterrows()
        ]

    data = {
        "user_id": user_id,
        "label": label,
        "profile_sha256": profile_hash,
        "without_genre_stance": rows(None),
        "with_genre_stance": rows(adjustment),
    }

    SNAP_DIR.mkdir(parents=True, exist_ok=True)

    path = SNAP_DIR / f"{label}.json"
    path.write_text(
        json.dumps(data, indent=2),
        encoding="utf-8",
    )

    print(
        f"Saved {path.name} "
        f"(profile sha256 {profile_hash[:12]}...)"
    )

    for variant in (
        "without_genre_stance",
        "with_genre_stance",
    ):
        print(f"\n{variant}:")

        for rank, item in enumerate(data[variant], 1):
            print(
                f"  {rank:>2}. "
                f"{item['title']:<42} "
                f"{item['score']:.4f}"
            )


def compare(label_a, label_b):
    for label in (label_a, label_b):
        if not LABEL_PATTERN.fullmatch(label):
            sys.exit("Invalid label.")

    path_a = SNAP_DIR / f"{label_a}.json"
    path_b = SNAP_DIR / f"{label_b}.json"

    if not path_a.exists() or not path_b.exists():
        sys.exit("One or both snapshot files do not exist.")

    a = json.loads(path_a.read_text(encoding="utf-8"))
    b = json.loads(path_b.read_text(encoding="utf-8"))

    print(
        f"A = {label_a} "
        f"(profile {a['profile_sha256'][:12]}...)\n"
        f"B = {label_b} "
        f"(profile {b['profile_sha256'][:12]}...)"
    )

    for variant in (
        "without_genre_stance",
        "with_genre_stance",
    ):
        titles_a = [
            item["title"] for item in a[variant]
        ]
        titles_b = [
            item["title"] for item in b[variant]
        ]

        print(
            f"\n{variant}: "
            f"overlap {len(set(titles_a) & set(titles_b))}/{TOP}"
        )

        print(f"  {'rank':<5}{'A':<40}B")

        for rank in range(TOP):
            print(
                f"  {rank + 1:<5}"
                f"{titles_a[rank]:<40}"
                f"{titles_b[rank]}"
            )

        print(
            "  left the top 10:    ",
            sorted(set(titles_a) - set(titles_b)) or "none",
        )

        print(
            "  entered the top 10: ",
            sorted(set(titles_b) - set(titles_a)) or "none",
        )


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "snapshot":
        snapshot(sys.argv[2], sys.argv[3])

    elif len(sys.argv) == 4 and sys.argv[1] == "compare":
        compare(sys.argv[2], sys.argv[3])

    else:
        sys.exit(__doc__)
