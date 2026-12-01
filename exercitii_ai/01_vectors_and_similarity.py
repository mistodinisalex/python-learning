# EXERCISE 1 - Vectors and similarity (the foundation of embeddings and semantic search)
#
# The idea in plain language:
# An AI model does not understand words, only numbers. Any text, image or product can be turned
# into a list of numbers (a "vector"). Similar things end up with vectors that are close together.
# The central question becomes: how close are two vectors? There are two common answers.
#
# Task:
# 1. euclidean_distance(a, b): the length of the "straight line" between two points.
# 2. cosine_similarity(a, b): how well two vectors point in the same direction
#    (1 = same direction, 0 = perpendicular, -1 = opposite).
#    Formula: dot(a, b) / (norm(a) * norm(b)).
# 3. nearest(query, vectors, metric): return the name of the most similar vector.
# 4. Show the difference: a vector and a version of itself that is 10x larger have a large
#    Euclidean distance but a cosine similarity of 1.0. Why does that matter when you compare
#    long texts with short texts?
# The vector dimensions below are hand-made: [animal, vehicle, food, size].
# In real models there are hundreds or thousands of dimensions, and they have no human-readable names.

import numpy as np

WORDS = {
    "cat":    np.array([0.9, 0.0, 0.1, 0.2]),
    "dog":    np.array([0.9, 0.0, 0.1, 0.4]),
    "car":    np.array([0.0, 0.9, 0.0, 0.5]),
    "truck":  np.array([0.0, 0.9, 0.0, 0.9]),
    "banana": np.array([0.1, 0.0, 0.9, 0.1]),
    "bread":  np.array([0.0, 0.0, 0.9, 0.2]),
}


def euclidean_distance(a, b):
    return float(np.sqrt(np.sum((a - b) ** 2)))


def cosine_similarity(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def nearest(query, vectors, metric):
    """metric = 'euclidean' (smaller is better) or 'cosine' (larger is better)."""
    if metric == "euclidean":
        return min(vectors, key=lambda name: euclidean_distance(query, vectors[name]))
    return max(vectors, key=lambda name: cosine_similarity(query, vectors[name]))


def main():
    # A new, unknown word with the profile of a large animal
    query = np.array([0.85, 0.0, 0.05, 0.8])

    print("Closest words to the query:")
    print("  euclidean:", nearest(query, WORDS, "euclidean"))
    print("  cosine   :", nearest(query, WORDS, "cosine"))

    print("\nCosine similarity to the query:")
    for name, v in WORDS.items():
        print(f"  {name:<8} {cosine_similarity(query, v):.3f}")

    # The scaling demonstration
    v = WORDS["cat"]
    v_big = v * 10
    print("\nSame vector, but 10 times larger:")
    print(f"  euclidean distance : {euclidean_distance(v, v_big):.3f}")
    print(f"  cosine similarity  : {cosine_similarity(v, v_big):.3f}")
    print("  -> cosine ignores how 'big' the vector is and only looks at its direction.")


if __name__ == "__main__":
    main()