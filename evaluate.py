"""
A simple way to check if the recommendations are reasonable.

The method is "leave-one-out hit rate": for each user, hide the product they
liked most, rebuild the recommender without it, and check whether that product
shows up in the top-N recommendations. Hit rate = hits / users.

It's a rough signal, not a proper benchmark. On a small handmade dataset the
number jumps around, so treat it as a sanity check.
"""

import pandas as pd
from recommender import Recommender

PRODUCTS_PATH = "data/products.csv"
INTERACTIONS_PATH = "data/user_interactions.csv"
TOP_N = 5


def evaluate(top_n=TOP_N):
    products = pd.read_csv(PRODUCTS_PATH)
    interactions = pd.read_csv(INTERACTIONS_PATH)
    users = interactions["user_id"].unique()

    hits = 0
    tested = 0

    for user in users:
        user_rows = interactions[interactions["user_id"] == user]

        # Need at least two interactions: one to hide, the rest to learn from.
        if len(user_rows) < 2:
            continue

        # Hide the product this user liked most, train on everything else.
        held_out = user_rows.sort_values("interaction_score", ascending=False).iloc[0]
        train = interactions.drop(held_out.name)

        rec = Recommender(products, train)
        recommended = rec.recommend_for_user(user, top_n=top_n)["product_id"].tolist()

        tested += 1
        if held_out["product_id"] in recommended:
            hits += 1

    hit_rate = hits / tested if tested else 0
    print(f"Users tested: {tested}")
    print(f"Hits (held-out product was recommended): {hits}")
    print(f"Hit rate @ top-{top_n}: {hit_rate:.2f}")


if __name__ == "__main__":
    evaluate()
