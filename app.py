"""
Streamlit front-end for PersonalizeX.

Two things you can do here:
  - Pick a user and see what we would recommend to them.
  - Pick a product and see similar products.

Run it with:  streamlit run app.py
"""

import streamlit as st
from recommender import Recommender


# Cache so we do not rebuild the matrix on every interaction.
@st.cache_resource
def load_recommender():
    return Recommender("data/products.csv", "data/user_interactions.csv")


rec = load_recommender()

st.title("PersonalizeX - Product Recommendation System")
st.write(
    "A small recommendation system that suggests products based on how users "
    "have interacted with them. It uses collaborative filtering with cosine "
    "similarity. This is a learning project, so the dataset is small and made up."
)

tab_user, tab_product = st.tabs(["Recommend for a user", "Find similar products"])


# ---- User-based recommendations ----
with tab_user:
    st.subheader("Recommend products for a user")

    user_id = st.selectbox("Select a user", rec.get_users())

    st.markdown("**Products this user already interacted with**")
    history = rec.get_user_interactions(user_id)
    st.dataframe(history, use_container_width=True, hide_index=True)
    st.caption(
        "Interaction score: 1 = viewed, 2 = added to cart, 3 = purchased, "
        "4 = liked / reviewed highly."
    )

    st.markdown("**Top 5 recommendations**")
    recommendations = rec.recommend_for_user(user_id, top_n=5)
    if recommendations.empty:
        st.info("Not enough overlap with other users to recommend anything yet.")
    else:
        st.dataframe(recommendations, use_container_width=True, hide_index=True)
        st.caption(
            "Score is the similarity-weighted interest from users with similar taste. "
            "Products the user already interacted with are left out."
        )


# ---- Item-based recommendations ----
with tab_product:
    st.subheader("Find products similar to a product")

    product_ids = list(rec.products["product_id"])
    selected = st.selectbox(
        "Select a product",
        product_ids,
        format_func=lambda pid: f"{pid} - {rec.get_product_name(pid)}",
    )

    similar = rec.similar_products(selected, top_n=5)
    if similar.empty:
        st.info("No similar products found for this item yet.")
    else:
        st.dataframe(similar, use_container_width=True, hide_index=True)
        st.caption(
            "Similarity is based on how users interacted with these products, "
            "not on the product description or category."
        )
