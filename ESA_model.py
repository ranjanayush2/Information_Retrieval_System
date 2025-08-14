import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------
# Step 1: Define concept space
# ---------------------------
concepts = {
    "machine_learning": "algorithms models classification regression supervised unsupervised learning",
    "data_science": "statistics probability data analysis machine learning visualization",
    "computer_networks": "tcp ip routing switching bandwidth latency protocols",
    "operating_systems": "process scheduling memory management file system threads",
    "cryptography": "encryption decryption security keys rsa aes hash"
}

# ---------------------------
# Step 2: Define documents
# ---------------------------
documents = [
    "We studied supervised learning algorithms for classification tasks.",
    "TCP and IP protocols are essential for data communication in networks.",
    "The operating system handles process scheduling and file systems.",
    "Cryptographic algorithms like RSA are used to secure communications."
]

doc_ids = [f"Doc{i+1}" for i in range(len(documents))]

# ---------------------------
# Step 3: Build TF-IDF for concept space
# ---------------------------
concept_names = list(concepts.keys())
concept_texts = list(concepts.values())

vectorizer = TfidfVectorizer()
concept_tfidf = vectorizer.fit_transform(concept_texts)

# ---------------------------
# Step 4: Map documents into concept space
# ---------------------------
def map_to_concept_space(text):
    tfidf_vec = vectorizer.transform([text])
    scores = cosine_similarity(tfidf_vec, concept_tfidf)[0]
    return scores  # vector length = number of concepts

doc_concept_vectors = np.array([map_to_concept_space(doc) for doc in documents])

# ---------------------------
# Step 5: Query processing
# ---------------------------
def search(query, top_k=3):
    query_vec = map_to_concept_space(query).reshape(1, -1)
    sims = cosine_similarity(query_vec, doc_concept_vectors)[0]
    ranked_idx = np.argsort(sims)[::-1]
    results = [(doc_ids[i], documents[i], sims[i]) for i in ranked_idx[:top_k]]
    return results

# ---------------------------
# Step 6: Example search
# ---------------------------
query = "How does RSA secure network communication?"
results = search(query)

print(f"Query: {query}")
print("Top matching documents:")
for doc_id, text, score in results:
    print(f"{doc_id} (score: {score:.4f}): {text}")
