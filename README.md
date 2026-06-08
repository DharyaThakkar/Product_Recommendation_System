# 🛒 Flipkart Product Recommendation System

A content-based recommendation system that suggests similar products using Natural Language Processing (NLP) techniques.

Built using:
- Python
- Scikit-Learn
- Pandas
- Streamlit
- TF-IDF Vectorization
- Cosine Similarity

---

## Features

✅ Product recommendations based on product metadata

✅ Content-based filtering

✅ Product image display

✅ Product pricing information

✅ Product links

✅ Interactive Streamlit UI

---

## Dataset

Flipkart E-Commerce Product Dataset

Features used:

- Product Name
- Description
- Brand
- Product Category

---

## Machine Learning Pipeline

### 1. Data Preprocessing

- Missing value handling
- Feature selection
- Text cleaning

### 2. Feature Engineering

Combined:

- Product Name
- Description
- Brand
- Category

into a single text representation.

### 3. TF-IDF Vectorization

Converted product text into numerical vectors using:

```python
TfidfVectorizer()
```

### 4. Similarity Computation

Computed pairwise similarity using:

```python
cosine_similarity()
```

### 5. Recommendation Generation

Top-N similar products are returned for a selected product.

---

## Tech Stack

| Technology | Usage |
|------------|--------|
| Python | Core Programming |
| Pandas | Data Processing |
| Scikit-Learn | ML Algorithms |
| Streamlit | Web Interface |
| Joblib | Model Persistence |

---

## Project Structure

```text
flipkart-product-recommender/
│
├── artifacts/
│   ├── df.pkl
│   └── similarity.pkl
│
├── data/
│   └── flipkart_com-ecommerce_sample.csv
│
├── src/
│   ├── preprocess.py
│   └── recommender.py
│
├── app.py
├── requirements.txt
└── README.md
```

---

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/flipkart-product-recommender.git
```

Move into the project:

```bash
cd flipkart-product-recommender
```

Create virtual environment:

```bash
python -m venv venv
```

Activate environment:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## Future Improvements

- Hybrid Recommendation System
- Collaborative Filtering
- User Preference Learning
- Deep Learning Based Embeddings

---

## Author

Dharya Thakkar