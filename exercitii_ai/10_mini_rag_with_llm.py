# EXERCISE 10 - Mini RAG: an assistant that answers only from your own documents
#
# The idea in plain language:
# A language model (LLM) knows nothing about your store's rules and, if you ask, it may make up an
# answer that sounds convincing (a hallucination). RAG means giving it, along with the question,
# the relevant fragments from your documents and asking it to answer only from them:
#   1. RETRIEVE: find the fragments closest to the question (as in exercise 9).
#   2. AUGMENT: paste them into the prompt, together with clear instructions.
#   3. GENERATE: the model words the answer based on them.
# The most important part for an employer is not the model call but MEASURING quality:
# if step 1 brings back the wrong document, any model will answer badly.
#
# Task:
# 1. Build a TF-IDF index (TfidfVectorizer) over the documents below.
# 2. retrieve(question, top_k): return the indices of the top_k most relevant documents.
# 3. build_prompt(question, fragments): a prompt with instructions (answer ONLY from the
#    fragments, say you don't know if the information is missing, cite the fragment number).
# 4. ask_llm(prompt): call the Anthropic API. If you have no key or the library is not installed,
#    the function returns None and the program prints the prompt (you can paste it into a chat by hand).
# 5. EVALUATION: you have a set of questions with a known correct document. Compute hit@1 (the
#    correct document is ranked first) and hit@2 (it is among the top two). Print the questions
#    where it fails.
# 6. Think about what would improve the results: stemming, synonyms, embeddings.
#
# For the real model call:
#   pip install anthropic
#   the API key goes in an environment variable, NEVER in the code and NEVER on GitHub:
#   PowerShell (current window only):  $env:ANTHROPIC_API_KEY = "your-key"
#   Set a spending limit in your developer account. An exercise like this costs very little.

import os

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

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

# (question, index of the document that contains the answer)
EVALUATION_SET = [
    ("how long does express delivery take", 1),
    ("how many days do refunds take", 0),
    ("until when is the gift card valid", 3),
    ("how do I cancel an order", 4),
    # Harder, more natural phrasings: real users do not copy the wording of the documents
    ("can I return an item I bought", 0),
    ("how long is the guarantee on a laptop", 2),
    ("where can I get my invoice", 5),
    ("when are you open on weekends", 6),
    ("can I pay when the package arrives", 7),
]


class Retriever:
    def __init__(self, documents):
        self.documents = documents
        self.vectorizer = TfidfVectorizer(token_pattern=r"\w+")
        self.matrix = self.vectorizer.fit_transform(documents)

    def retrieve(self, question, top_k=2):
        q = self.vectorizer.transform([question])
        scores = cosine_similarity(q, self.matrix)[0]
        return [int(i) for i in scores.argsort()[::-1][:top_k]]


def build_prompt(question, fragments):
    context = "\n".join(f"[{i + 1}] {f}" for i, f in enumerate(fragments))
    return (
        "You are the assistant of an online store. Answer the question using ONLY the information "
        "in the fragments below.\n"
        "If the answer is not in the fragments, say clearly that you don't know and do not make anything up.\n"
        "At the end, state the number of the fragment you used.\n\n"
        f"Fragments:\n{context}\n\n"
        f"Question: {question}"
    )


def ask_llm(prompt):
    """Return the model's answer, or None if it cannot be called (no key / no library)."""
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return None
    try:
        from anthropic import Anthropic
    except ImportError:
        return None
    try:
        client = Anthropic()   # reads the key from the environment variable by itself
        response = client.messages.create(
            model="claude-sonnet-5-5",
            max_tokens=400,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text
    except Exception as e:
        print(f"The API call failed: {e}")
        return None


def evaluate(retriever, evaluation_set):
    hit1 = hit2 = 0
    failures = []
    for question, correct in evaluation_set:
        top = retriever.retrieve(question, top_k=2)
        hit1 += top[0] == correct
        hit2 += correct in top
        if top[0] != correct:
            failures.append((question, correct, top))
    n = len(evaluation_set)
    return hit1 / n, hit2 / n, failures


def main():
    retriever = Retriever(DOCUMENTS)

    print("=== RETRIEVAL EVALUATION ===")
    h1, h2, failures = evaluate(retriever, EVALUATION_SET)
    print(f"hit@1: {h1:.0%} | hit@2: {h2:.0%}")
    for question, correct, top in failures:
        print(f"  Failure: '{question}' -> expected [{correct}], got {top}")

    print("\n=== RAG DEMO ===")
    question = "how long does express delivery take"
    indices = retriever.retrieve(question, top_k=2)
    fragments = [DOCUMENTS[i] for i in indices]
    prompt = build_prompt(question, fragments)

    answer = ask_llm(prompt)
    if answer is None:
        print("(Model not called: ANTHROPIC_API_KEY or the anthropic library is missing.)")
        print("The prompt that was built, which you can paste into a chat by hand:\n")
        print(prompt)
    else:
        print(answer)


if __name__ == "__main__":
    main()