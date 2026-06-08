import pandas as pd
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

print("Loading dataset...")

df = pd.read_csv(
    "data/flipkart_com-ecommerce_sample.csv"
)

# Required columns
cols = [
    "product_name",
    "description",
    "brand",
    "product_category_tree",
    "image",
    "product_url",
    "discounted_price",
    "retail_price"
]

df = df[cols]

df = df.fillna("")

# Create combined feature text
df["combined"] = (
    df["product_name"].astype(str)
    + " "
    + df["description"].astype(str)
    + " "
    + df["brand"].astype(str)
    + " "
    + df["product_category_tree"].astype(str)
)

print("Vectorizing...")

tfidf = TfidfVectorizer(
    stop_words="english",
    max_features=7000
)

tfidf_matrix = tfidf.fit_transform(
    df["combined"]
)

print("Calculating similarity...")

similarity = cosine_similarity(
    tfidf_matrix,
    tfidf_matrix
)

joblib.dump(df, "artifacts/df.pkl")
joblib.dump(similarity, "artifacts/similarity.pkl")

print("Done!")