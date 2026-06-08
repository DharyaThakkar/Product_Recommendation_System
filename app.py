import streamlit as st
import joblib
import ast

from src.recommender import recommend_products

df = joblib.load("artifacts/df.pkl")

st.set_page_config(
    page_title="Flipkart Product Recommender",
    layout="wide"
)

st.markdown("""
<h1 style='text-align:center'>
🛒 Flipkart Product Recommendation System
</h1>

<p style='text-align:center'>
Content-Based Recommendation using TF-IDF and Cosine Similarity
</p>
""", unsafe_allow_html=True)

st.markdown("---")

with st.sidebar:

    st.header("Project Information")

    st.metric(
        "Products",
        len(df)
    )

    st.markdown("""
    ### ML Techniques

    - TF-IDF
    - Cosine Similarity
    - NLP
    - Content-Based Filtering
    """)

product_list = sorted(
    df["product_name"]
    .dropna()
    .unique()
)

selected_product = st.selectbox(
    "Select Product",
    product_list
)

if st.button("Get Recommendations"):

    recommendations = recommend_products(
        selected_product
    )

    if recommendations is None:

        st.error(
            "Product not found"
        )

    else:

        st.success(
            "Recommended Products"
        )

        cols = st.columns(5)

        for idx, (_, row) in enumerate(
            recommendations.iterrows()
        ):

            with cols[idx]:

                try:

                    images = ast.literal_eval(
                        row["image"]
                    )

                    if len(images) > 0:
                        st.image(
                            images[0],
                            use_container_width=True
                        )

                except:
                    pass

                st.markdown(
                    f"**{row['product_name']}**"
                )

                st.write(
                    f"🏷️ Brand: {row['brand']}"
                )

                if row["discounted_price"] != "":
                    st.write(
                        f"💰 ₹{row['discounted_price']}"
                    )

                st.link_button(
                    "View Product",
                    row["product_url"]
                )