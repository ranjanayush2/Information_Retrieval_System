# ----------------------- Preprocessing -----------------------
from collections import Counter, defaultdict
import math
import re
from typing import List, Tuple, Dict

# Small list of common English stopwords to ignore in indexing/search
STOPWORDS = {
    'the','is','in','and','to','of','a','an','for','on','by','with','as','that','this','it',
    'be','are','or','from','at','which'
}

def tokenize(text: str) -> List[str]:
    """
    Lowercase and split text into tokens.
    Splits on non-alphanumeric characters and removes stopwords.
    """
    text = text.lower()
    tokens = re.split(r'[^a-z0-9]+', text)
    return [t for t in tokens if t and t not in STOPWORDS]

def simple_stem(token: str) -> str:
    """
    Apply a very basic stemming by removing common suffixes.
    This helps group similar words (e.g., running -> run).
    """
    for suf in ('ing','ed','ly','s','es','ment','tion','ions'):
        if token.endswith(suf) and len(token) - len(suf) >= 3:
            return token[:-len(suf)]
    return token

def preprocess(text: str) -> List[str]:
    """
    Full preprocessing pipeline: tokenization + stemming.
    """
    return [simple_stem(t) for t in tokenize(text)]

# ----------------------- TF-IDF Index -----------------------
class VSMIndex:
    """
    Implements a basic Vector Space Model (TF-IDF + cosine similarity)
    for information retrieval.
    """
    def __init__(self):
        # Store original documents
        self.docs: List[str] = []
        # Tokenized and preprocessed versions of each document
        self.doc_tokens: List[List[str]] = []
        # Vocabulary: term -> index
        self.vocab: Dict[str,int] = {}
        # Document frequency: number of docs containing each term
        self.df: Dict[str,int] = defaultdict(int)
        # Inverse document frequency: term -> weight
        self.idf: Dict[str,float] = {}
        # TF-IDF weights per document: list of dict(term -> weight)
        self.tf_idf: List[Dict[str,float]] = []
        # Precomputed vector norms for each document
        self.doc_norm: List[float] = []

    def add_documents(self, documents: List[str]):
        """
        Add a list of documents to the index and compute TF-IDF weights.
        """
        for doc in documents:
            self._add_doc(doc)
        self._compute_idf()
        self._compute_tf_idf()

    def _add_doc(self, doc: str):
        """
        Add a single document to the index: tokenize, stem, update vocab & DF.
        """
        tokens = preprocess(doc)
        self.docs.append(doc)
        self.doc_tokens.append(tokens)
        seen = set()
        for t in tokens:
            # Assign a new index if term not seen before
            if t not in self.vocab:
                self.vocab[t] = len(self.vocab)
            # Increment document frequency once per document
            if t not in seen:
                self.df[t] += 1
                seen.add(t)

    def _compute_idf(self):
        """
        Compute inverse document frequency for each term:
        idf = log(N / (1 + df)) + 1
        Adding 1 in denominator avoids division by zero and +1 in result
        ensures non-negative weights.
        """
        N = len(self.docs)
        for term, df in self.df.items():
            self.idf[term] = math.log(N / (1 + df)) + 1.0

    def _compute_tf_idf(self):
        """
        Compute TF-IDF weights for each document and precompute norms.
        TF = 1 + log(freq) if freq > 0
        """
        self.tf_idf = []
        self.doc_norm = []
        for tokens in self.doc_tokens:
            tf = Counter(tokens)
            vec = {}
            norm_sq = 0.0
            for term, freq in tf.items():
                w_tf = 1.0 + math.log(freq) if freq > 0 else 0.0
                w = w_tf * self.idf.get(term, 0.0)
                vec[term] = w
                norm_sq += w*w
            norm = math.sqrt(norm_sq) if norm_sq > 0 else 1.0
            self.tf_idf.append(vec)
            self.doc_norm.append(norm)

    def _query_vector(self, query: str) -> Tuple[Dict[str,float], float]:
        """
        Convert a query string into a TF-IDF vector and compute its norm.
        """
        tokens = preprocess(query)
        tf = Counter(tokens)
        vec = {}
        norm_sq = 0.0
        for term, freq in tf.items():
            if term not in self.idf:
                continue  # Skip terms not in the index
            w_tf = 1.0 + math.log(freq) if freq > 0 else 0.0
            w = w_tf * self.idf.get(term, 0.0)
            vec[term] = w
            norm_sq += w*w
        norm = math.sqrt(norm_sq) if norm_sq > 0 else 1.0
        return vec, norm

    def search(self, query: str, top_k: int = 5) -> List[Tuple[int, float]]:
        """
        Search for the query and return top_k results as (doc_id, score).
        Cosine similarity is used for ranking.
        """
        qvec, qnorm = self._query_vector(query)
        if not qvec:
            return []
        scores = []
        for doc_id, dvec in enumerate(self.tf_idf):
            # Compute dot product between query and doc
            dot = 0.0
            for term, wq in qvec.items():
                dot += wq * dvec.get(term, 0.0)
            denom = qnorm * self.doc_norm[doc_id]
            score = dot / denom if denom != 0 else 0.0
            if score > 0:
                scores.append((doc_id, score))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

    def snippet(self, doc_id: int, query: str, max_chars: int = 160) -> str:
        """
        Generate a short snippet from the document showing where query terms appear.
        """
        terms = set(preprocess(query))
        doc = self.docs[doc_id]
        low = doc.lower()
        best_pos = None
        for t in terms:
            m = re.search(r'\b' + re.escape(t), low)
            if m:
                pos = m.start()
                if best_pos is None or pos < best_pos:
                    best_pos = pos
        if best_pos is None:
            snippet = (doc[:max_chars] + '...') if len(doc) > max_chars else doc
        else:
            start = max(0, best_pos - 30)
            snippet = doc[start:start+max_chars]
            if start > 0:
                snippet = '...' + snippet
            if start + max_chars < len(doc):
                snippet += '...'
        return snippet

# ----------------------- Demo -----------------------
if __name__ == '__main__':
    # Example set of small documents
    documents = [
        "The quick brown fox jumps over the lazy dog.",
        "A fast fox and a quick dog play in the garden.",
        "Machine learning algorithms can analyze text data efficiently.",
        "Natural language processing and information retrieval use TF-IDF and cosine similarity.",
        "The dog chased the cat across the garden and into the house.",
        "Optimization algorithms such as simulated annealing and gradient descent are useful in AI."
    ]

    # Build the index
    index = VSMIndex()
    index.add_documents(documents)

    # Example queries
    queries = [
        "quick fox",
        "information retrieval tf-idf",
        "garden dog",
        "simulated annealing optimization"
    ]

    # Run search for each query and print results
    for q in queries:
        print("="*80)
        print("Query:", q)
        results = index.search(q, top_k=3)
        if not results:
            print("No matching documents found.")
            continue
        for rank, (doc_id, score) in enumerate(results, start=1):
            print(f"{rank}. (doc_id={doc_id}, score={score:.4f})")
            print("   Snippet:", index.snippet(doc_id, q))
        print()
