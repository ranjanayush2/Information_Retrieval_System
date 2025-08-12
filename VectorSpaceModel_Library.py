import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np

# Download stopwords if not already done
nltk.download('stopwords')
nltk.download('punkt')

# Example corpus
documents = [
    "The quick brown fox jumps over the lazy dog.",
    "A fast fox and a quick dog play in the garden.",
    "Machine learning algorithms can analyze text data efficiently.",
    "Natural language processing and information retrieval use TF-IDF and cosine similarity.",
    "The dog chased the cat across the garden and into the house.",
    "Optimization algorithms such as simulated annealing and gradient descent are useful in AI."
]

# Define preprocessing: remove stopwords and lowercase
stop_words = set(stopwords.words('english'))

def tokenize(text):
    tokens = nltk.word_tokenize(text.lower())
    return [t for t in tokens if t.isalpha() and t not in stop_words]

# Create TF-IDF vectorizer with custom tokenizer
vectorizer = TfidfVectorizer(tokenizer=tokenize)
tfidf_matrix = vectorizer.fit_transform(documents)

# Search function using cosine similarity
def search(query, top_k=3):
    query_vec = vectorizer.transform([query])
    scores = np.dot(tfidf_matrix, query_vec.T).toarray().ravel()
    ranked_indices = np.argsort(scores)[::-1]
    results = [(i, scores[i]) for i in ranked_indices if scores[i] > 0][:top_k]
    return results

# Example queries
for q in ["quick fox", "information retrieval tf-idf", "garden dog"]:
    print(f"\nQuery: {q}")
    results = search(q)
    for idx, score in results:
        print(f"Doc {idx} | Score: {score:.4f} | {documents[idx]}")
