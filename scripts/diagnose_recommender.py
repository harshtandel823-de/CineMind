
"""
Read-only recommender diagnostics. Saves nothing.

Usage: python scripts/diagnose_recommender.py [user_id]
"""

import sys
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "recommendation"))

import v2_personalized_recommender as v2

user_id = sys.argv[1] if len(sys.argv) > 1 else "cinemind_app_demo"

movies, features, plot, meta = v2.load_movie_data()
profile = v2.load_user_profile(user_id)
model = SentenceTransformer(v2.MODEL_NAME)
preferences = v2.collect_preferences(profile)

n = len(movies)
valid = movies["overview"].astype(str).str.strip().ne("").to_numpy()

sim_cache = {}


def sims(description):
    if description not in sim_cache:
        sim_cache[description] = v2.calculate_similarity(
            description, plot, meta, model
        )
    return sim_cache[description]


def score(prefs):
    pos = np.zeros(n)
    neg = np.zeros(n)
    pos_w = neg_w = 0

    for p in prefs:
        s = sims(p["description"])
        if p["sentiment"] == "positive":
            pos += s * p["weight"]
            pos_w += p["weight"]
        else:
            neg += s * p["weight"]
            neg_w += p["weight"]

    if pos_w:
        pos /= pos_w
    if neg_w:
        neg /= neg_w

    return pos - v2.NEGATIVE_PENALTY * neg, pos, neg


def ranking(final):
    masked = np.where(valid, final, -np.inf)
    return np.argsort(-masked, kind="stable")


def title(i):
    return movies.iloc[i]["title"]


def genres(i):
    return ", ".join(
        str(g) for g in v2.parse_json_list(features.iloc[i]["genres"])
    )


pos_total = sum(
    p["weight"] for p in preferences if p["sentiment"] == "positive"
)
neg_total = sum(
    p["weight"] for p in preferences if p["sentiment"] == "negative"
)

# 1. PREFERENCE WEIGHTS
print("\n1. PREFERENCE WEIGHTS")
print("-" * 70)
print(f"{'':<4}{'source':<10}{'weight':>6}{'share':>8}  description")

for p in sorted(preferences, key=lambda p: (p["sentiment"], -p["weight"])):
    positive = p["sentiment"] == "positive"
    total = pos_total if positive else neg_total
    print(
        f"{'+' if positive else '-':<4}{p['source']:<10}{p['weight']:>6}"
        f"{p['weight'] / total:>8.1%}  {p['description']}"
    )

print(f"\nTotal positive weight: {pos_total} | negative weight: {neg_total}")

# 2. EMBEDDING COSINE BETWEEN CONTRASTING PHRASES
print("\n2. EMBEDDING COSINE BETWEEN CONTRASTING PHRASES")
print("-" * 70)

pairs = [
    ("exciting action sequences", "unnecessarily long action sequences"),
    ("unpredictable storyline", "predictable screenplay"),
    ("action", "exciting action sequences"),
]

for a, b in pairs:
    vec = model.encode(
        [a, b],
        normalize_embeddings=True,
        convert_to_numpy=True
    )
    print(f"cos = {float(vec[0] @ vec[1]):.3f}  |  {a!r} vs {b!r}")

# 3. CONSISTENCY WITH THE REAL RECOMMENDER
final, pos, neg = score(preferences)
order = ranking(final)
base_top = [int(i) for i in order[:10]]

print("\n3. CONSISTENCY WITH THE REAL RECOMMENDER")
print("-" * 70)

official = v2.generate_recommendations(
    movies, features, plot, meta, profile, model, top_n=10
)["title"].tolist()

mine = [title(i) for i in base_top]
print("Top-10 titles identical:", official == mine)

if official != mine:
    print("  official:", official)
    print("  script  :", mine)

# 4. SCORE SPREAD ACROSS RANKS
print("\n4. SCORE SPREAD ACROSS RANKS")
print("-" * 70)

for rank in (1, 5, 10, 25, 50, 100):
    print(f"rank {rank:>3}: {final[order[rank - 1]]:.4f}")

print(f"gap rank 1 to rank 10: {final[order[0]] - final[order[9]]:.4f}")
print(f"std of final score over valid movies: {final[valid].std():.4f}")

# 5. COUNTERFACTUAL TOP-10s
print("\n5. COUNTERFACTUAL TOP-10s")
print("-" * 70)

latest = {
    "exciting action sequences",
    "unnecessarily long action sequences"
}

variants = {
    "without the 2 action entries from the latest review":
        [p for p in preferences if p["description"] not in latest],
    "legacy preferences only":
        [p for p in preferences if p["source"] == "legacy"],
    "specific preferences only":
        [p for p in preferences if p["source"] == "specific"],
}

base_titles = set(mine)

for name, prefs in variants.items():
    if not any(p["sentiment"] == "positive" for p in prefs):
        print(f"\n[{name}] skipped: no positive preferences")
        continue

    v_final, _, _ = score(prefs)
    v_top = [int(i) for i in ranking(v_final)[:10]]
    v_titles = [title(i) for i in v_top]

    print(
        f"\n[{name}]\n"
        f"  overlap with full top-10: {len(base_titles & set(v_titles))}/10"
    )
    for rank, t in enumerate(v_titles, 1):
        print(f"  {rank}. {t}")

# 6. TOP CONTRIBUTORS TO EACH TOP-10 SCORE
print("\n6. TOP CONTRIBUTORS TO EACH TOP-10 SCORE")
print("-" * 70)

positives = [p for p in preferences if p["sentiment"] == "positive"]
negatives = [p for p in preferences if p["sentiment"] == "negative"]

for rank, i in enumerate(base_top, 1):
    plus = sorted(
        (
            p["weight"] * sims(p["description"])[i] / pos_total,
            p["description"]
        )
        for p in positives
    )[::-1][:3]

    minus = sorted(
        (
            v2.NEGATIVE_PENALTY * p["weight"] * sims(p["description"])[i]
            / neg_total,
            p["description"]
        )
        for p in negatives
    )[::-1][:3]

    print(f"\n{rank}. {title(i)}  [{genres(i)}]  final={final[i]:.4f}")
    print("   + " + "; ".join(f"{d} ({v:.3f})" for v, d in plus))
    print("   - " + "; ".join(f"{d} ({v:.3f})" for v, d in minus))

print("\nDiagnostics finished. Nothing was saved.")
