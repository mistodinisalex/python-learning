# EXERCISE 6 - Logistic regression from scratch (default risk on a loan)
#
# The idea in plain language:
# Linear regression predicts an arbitrary number (a price). For a yes/no question (will the
# loan be repaid or not?) we want a probability between 0 and 1. We still compute a linear
# combination of the inputs, then pass the result through a "sigmoid" function, which squeezes
# any number into the interval (0, 1). Training is the same gradient descent as in exercise 2,
# but with a different error measure (log loss), which punishes confident wrong predictions hard.
#
# Task:
# 1. sigmoid(z) = 1 / (1 + e^-z).
# 2. log_loss(y, p) = -mean( y*log(p) + (1-y)*log(1-p) ). Clip p to [1e-9, 1-1e-9]
#    so you never compute log(0).
# 3. Train the model: the gradient for the weights is (1/n) * X.T @ (p - y), where p = sigmoid(X @ w).
# 4. Synthetic data: credit score, income, debt ratio -> default (0/1).
#    Standardize the inputs and add a column of ones for the bias.
# 5. Evaluate on a test set: accuracy, precision, recall at threshold 0.5.
# 6. Print a table for thresholds 0.2, 0.35, 0.5, 0.65 and show how precision and recall change.
#    Which threshold would a cautious bank pick? And one that wants to approve as many loans as possible?
# Question to think about: what do you notice about the weights (sign and size)? Do they match
# the economic logic?

import numpy as np

rng = np.random.default_rng(3)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def log_loss(y, p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def generate_data(n=1500):
    score = rng.normal(650, 80, n)
    income = rng.normal(6000, 1800, n)
    debt_ratio = rng.uniform(0.05, 0.9, n)
    X = np.column_stack([score, income, debt_ratio])
    # The hidden "truth" the model has to discover
    z = -0.02 * (score - 650) - 0.0004 * (income - 6000) + 4.0 * (debt_ratio - 0.4) - 1.2
    y = (rng.random(n) < sigmoid(z)).astype(int)
    return X, y


def train(X, y, learning_rate=0.5, iterations=1000):
    n, k = X.shape
    w = np.zeros(k)
    for i in range(iterations + 1):
        p = sigmoid(X @ w)
        if i in (0, 10, 50, 200, 1000):
            print(f"  iteration {i:>4}: log loss = {log_loss(y, p):.4f}")
        w -= learning_rate * (1 / n) * X.T @ (p - y)
    return w


def evaluate(y, pred):
    tp = int(np.sum((y == 1) & (pred == 1)))
    fp = int(np.sum((y == 0) & (pred == 1)))
    fn = int(np.sum((y == 1) & (pred == 0)))
    accuracy = float(np.mean(y == pred))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return accuracy, precision, recall


def main():
    X_raw, y = generate_data()
    print(f"Default rate in the data: {y.mean():.1%}\n")

    # Train/test split
    idx = rng.permutation(len(y))
    cutoff = int(0.8 * len(y))
    tr, te = idx[:cutoff], idx[cutoff:]

    # Standardize with the mean and std from the TRAINING set (otherwise we "leak" test information)
    mean, std = X_raw[tr].mean(axis=0), X_raw[tr].std(axis=0)
    X = np.column_stack([np.ones(len(y)), (X_raw - mean) / std])

    print("Training:")
    w = train(X[tr], y[tr])
    print("\nWeights (bias, score, income, debt ratio):", np.round(w, 3))

    p_test = sigmoid(X[te] @ w)
    print(f"\n{'threshold':>10}{'accuracy':>11}{'precision':>11}{'recall':>9}")
    for threshold in (0.2, 0.35, 0.5, 0.65):
        acc, prec, rec = evaluate(y[te], (p_test >= threshold).astype(int))
        print(f"{threshold:>10}{acc:>11.3f}{prec:>11.3f}{rec:>9.3f}")


if __name__ == "__main__":
    main()