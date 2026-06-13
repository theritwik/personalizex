"""
Recommendation logic for PersonalizeX.

Builds a user-item matrix from the interaction data and uses cosine similarity
for two kinds of recommendations:

- user-based: find users with similar taste and suggest what they liked
- item-based: find products that get interacted with in a similar way

Everything stays in pandas so the matrix is easy to print and check by hand.
"""

import os
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


class Recommender:
    def __init__(self, products="data/products.csv",
                 interactions="data/user_interactions.csv"):
        # Accept a file path or an already-loaded DataFrame. The DataFrame option
        # is mainly so evaluate.py can pass in a training split without writing a
        # temp file to disk.
        self.products = products if isinstance(products, pd.DataFrame) else pd.read_csv(products)
        self.interactions = (interactions if isinstance(interactions, pd.DataFrame)
                             else pd.read_csv(interactions))

        self._build_matrix()
        self._build_similarities()

    def _build_matrix(self):
        # Rows = users, columns = products, values = interaction score.
        # Missing combinations become 0 (the user never touched that product).
        self.user_item = self.interactions.pivot_table(
            index="user_id",
            columns="product_id",
            values="interaction_score",
            fill_value=0,
        )

    def _build_similarities(self):
        # User-user similarity: compare the rows of the matrix.
        user_sim = cosine_similarity(self.user_item)
        self.user_similarity = pd.DataFrame(
            user_sim,
            index=self.user_item.index,
            columns=self.user_item.index,
        )

        # Item-item similarity: compare the columns, so we transpose first.
        item_sim = cosine_similarity(self.user_item.T)
        self.item_similarity = pd.DataFrame(
            item_sim,
            index=self.user_item.columns,
            columns=self.user_item.columns,
        )

    # ---- small helpers ----

    def get_users(self):
        return list(self.user_item.index)

    def get_product_name(self, product_id):
        row = self.products[self.products["product_id"] == product_id]
        if row.empty:
            return product_id
        return row.iloc[0]["product_name"]

    def get_user_interactions(self, user_id):
        """Return the products a user already interacted with, as a DataFrame."""
        user_rows = self.interactions[self.interactions["user_id"] == user_id]
        merged = user_rows.merge(self.products, on="product_id")
        columns = ["product_id", "product_name", "category", "interaction_score"]
        return merged[columns].sort_values("interaction_score", ascending=False)

    # ---- user-based recommendation ----

    def recommend_for_user(self, user_id, top_n=5):
        """
        Recommend products for a user based on users with similar taste.

        Each other user's scores are weighted by how similar they are to this
        user, then summed. Products that similar users liked end up on top.
        """
        if user_id not in self.user_item.index:
            return pd.DataFrame(columns=["product_id", "product_name", "category", "score"])

        # Similarity of this user to everyone else (drop the user themselves).
        similarities = self.user_similarity[user_id].drop(user_id)

        # Weighted sum of interactions across the other users.
        other_users = self.user_item.loc[similarities.index]
        weighted = other_users.multiply(similarities, axis=0)
        scores = weighted.sum(axis=0)

        # Divide by total similarity so a popular product does not always win
        # just because many users touched it. Guard against divide-by-zero.
        sim_total = similarities.sum()
        if sim_total > 0:
            scores = scores / sim_total

        # Remove products the user has already interacted with.
        already_seen = self.user_item.loc[user_id]
        scores = scores[already_seen == 0]

        # Keep only products with a positive score and take the top N.
        scores = scores[scores > 0].sort_values(ascending=False).head(top_n)

        return self._scores_to_frame(scores)

    # ---- item-based recommendation ----

    def similar_products(self, product_id, top_n=5):
        """Find products that are interacted with in a similar pattern."""
        if product_id not in self.item_similarity.index:
            return pd.DataFrame(columns=["product_id", "product_name", "category", "score"])

        sims = self.item_similarity[product_id].drop(product_id)
        sims = sims[sims > 0].sort_values(ascending=False).head(top_n)

        return self._scores_to_frame(sims)

    # ---- shared formatting ----

    def _scores_to_frame(self, scores):
        """Turn a Series of (product_id -> score) into a readable DataFrame."""
        frame = scores.reset_index()
        frame.columns = ["product_id", "score"]
        frame = frame.merge(self.products, on="product_id")
        frame["score"] = frame["score"].round(3)
        return frame[["product_id", "product_name", "category", "price", "rating", "score"]]


if __name__ == "__main__":
    # Quick manual check when running this file directly.
    base = os.path.dirname(os.path.abspath(__file__))
    rec = Recommender(
        os.path.join(base, "data", "products.csv"),
        os.path.join(base, "data", "user_interactions.csv"),
    )

    print("Users:", rec.get_users())
    print("\nWhat U1 already interacted with:")
    print(rec.get_user_interactions("U1").to_string(index=False))
    print("\nTop recommendations for U1:")
    print(rec.recommend_for_user("U1").to_string(index=False))
    print("\nProducts similar to P001 (Wireless Earbuds):")
    print(rec.similar_products("P001").to_string(index=False))
