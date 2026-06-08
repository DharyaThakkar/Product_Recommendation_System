import joblib

df = joblib.load("artifacts/df.pkl")
similarity = joblib.load("artifacts/similarity.pkl")


def recommend_products(product_name, top_n=5):

    idx = df[
        df["product_name"].str.lower()
        == product_name.lower()
    ].index

    if len(idx) == 0:
        return None

    idx = idx[0]

    scores = list(
        enumerate(similarity[idx])
    )

    scores = sorted(
        scores,
        key=lambda x: x[1],
        reverse=True
    )

    scores = scores[1:top_n + 1]

    indices = [i[0] for i in scores]

    return df.iloc[indices]