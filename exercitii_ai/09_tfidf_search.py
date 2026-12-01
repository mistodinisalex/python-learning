# EXERCISE 9 - A mini search engine with TF-IDF (from text to numbers)
#
# The idea in plain language:
# To search through texts you have to turn them into vectors, then compare the vectors (as in
# exercise 1). TF-IDF is the simplest good method:
#   TF  (term frequency)          = how often a word appears in a document
#   IDF (inverse document freq.)  = how rare the word is across the whole collection
# A word that is frequent in one document but rare elsewhere ("refunds") is informative. A word
# that appears everywhere ("the", "for") says nothing, and IDF "turns it down".
# The limit: only identical words match. "Money back" will not find "refund".
# Modern models (embeddings) fix exactly that, using vectors that capture meaning.
#
# Task:
# 1. split_into_words(text): lowercase, words only (re.findall).
# 2. Build the vocabulary (all distinct words in the collection, in alphabetical order).
# 3. Compute the IDF of each word:  idf = log((1 + N) / (1 + df)) + 1
#    (N = number of documents, df = number of documents the word appears in).
# 4. Each document becomes a vector: tf (occurrences / number of words) * idf, then normalized
#    to length 1.
# 5. search(question, top_k): turn the question into a vector the same way, compute the cosine
#    similarity with each document and return the best top_k.
# 6. Compare the result order with TfidfVectorizer from scikit-learn.
# 7. Try a question with synonyms (e.g. "money back") and watch where the engine fails.

import math
import re

import numpy as np

DOCUMENTS = [
    "Refunds are processed within 14 days of receiving the package, with the receipt.",
    "Standard delivery takes 2-3 business days, while express delivery arrives within 24 hours.",
    "The warranty on electronic products is 24 months and covers manufacturing defects.",
    "A gift card can be used in any store and is valid for 12 months from purchase.",
    "To cancel an order, contact support before the product has been shipped.",
    "Invoices are sent by email and can be downloaded from your account, in the orders section.",
    "Store opening hours are Monday to Friday, 9 to 18, and Saturday until 14.",
    "Payment can be made by card, bank transfer or cash on delivery.",
]


def split_into_words(text):
    return re.findall(r"\w+", text.lower())


def build_index(documents):
    tokens = [split_into_words(d) for d in documents]
    vocabulary = sorted({w for doc in tokens for w in doc})
    position = {word: i for i, word in enumerate(vocabulary)}
    n = len(documents)

    idf = np.zeros(len(vocabulary))
    for word, i in position.items():
        df = sum(1 for doc in tokens if word in doc)
        idf[i] = math.log((1 + n) / (1 + df)) + 1

    matrix = np.array([vectorize(doc, position, idf) for doc in tokens])
    return position, idf, matrix


def vectorize(tokens, position, idf):
    v = np.zeros(len(position))
    for word in tokens:
        if word in position:               # unknown words are ignored
            v[position[word]] += 1
    if len(tokens) > 0:
        v = v / len(tokens)
    v = v * idf
    norm = np.linalg.norm(v)
    return v / norm if norm > 0 else v


def search(question, position, idf, matrix, top_k=3):
    q = vectorize(split_into_words(question), position, idf)
    # The vectors are already normalized, so the dot product = cosine similarity
    scores = matrix @ q
    order = np.argsort(-scores)[:top_k]
    return [(int(i), float(scores[i])) for i in order]


def main():
    position, idf, matrix = build_index(DOCUMENTS)
    print(f"Vocabulary: {len(position)} words, {len(DOCUMENTS)} documents\n")

    questions = [
        "how long does delivery take",
        "can I return the product",
        "get my money back for an order",   # synonyms: the engine will struggle
    ]

    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    vectorizer = TfidfVectorizer(token_pattern=r"\w+")
    sk_matrix = vectorizer.fit_transform(DOCUMENTS)

    for question in questions:
        print(f"Question: '{question}'")
        for i, score in search(question, position, idf, matrix):
            print(f"  [{i}] score {score:.3f}  {DOCUMENTS[i][:70]}")
        sk_scores = cosine_similarity(vectorizer.transform([question]), sk_matrix)[0]
        sk_top = [int(i) for i in np.argsort(-sk_scores)[:3]]
        print(f"  sklearn ranking -> {sk_top}\n")


if __name__ == "__main__":
    main()