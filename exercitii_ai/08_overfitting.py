# EXERCISE 8 - Overfitting: when a model "memorizes" instead of understanding
#
# The idea in plain language:
# A model that is too simple misses the real pattern (underfitting). A model that is too flexible
# also learns the noise in the training data: it passes perfectly through the points but is wrong
# on new data (overfitting). The only honest measure is the error on data the model has NOT seen.
# This is the most important practical concept in ML.
#
# Task:
# 1. Generate 40 points following y = sin(x) + noise, with x between -3 and 3.
# 2. Split them: 20 for training, 20 for testing (chosen at random).
# 3. For polynomial degrees 1, 2, 3, 5, 8, 12, fit a polynomial on the training data
#    (numpy.polynomial.Polynomial.fit) and compute the mean squared error (MSE) on the training
#    set and on the test set.
# 4. Print the table and the degree with the lowest error on the TEST set.
# 5. Increase the training set to 200 points and repeat for degree 12. What happens to the gap
#    between the training error and the test error? Why?
# 6. Bonus: use matplotlib to plot the data and the curves for degrees 1, 3 and 12
#    (pip install matplotlib).
# Conclusion to word yourself: the training error always drops as complexity grows; the test
# error drops for a while, then rises. The minimum is the right choice.

import numpy as np
from numpy.polynomial import Polynomial

rng = np.random.default_rng(5)


def generate(n):
    x = rng.uniform(-3, 3, n)
    y = np.sin(x) + rng.normal(0, 0.3, n)
    return x, y


def mse(y_true, y_pred):
    return float(np.mean((y_true - y_pred) ** 2))


def evaluate_degree(degree, x_tr, y_tr, x_te, y_te):
    polynomial = Polynomial.fit(x_tr, y_tr, deg=degree)
    return mse(y_tr, polynomial(x_tr)), mse(y_te, polynomial(x_te))


def main():
    x, y = generate(40)
    idx = rng.permutation(40)
    tr, te = idx[:20], idx[20:]

    print("With 20 training points:")
    print(f"{'degree':>8}{'train MSE':>12}{'test MSE':>12}")
    test_errors = {}
    for degree in (1, 2, 3, 5, 8, 12):
        e_tr, e_te = evaluate_degree(degree, x[tr], y[tr], x[te], y[te])
        test_errors[degree] = e_te
        print(f"{degree:>8}{e_tr:>12.4f}{e_te:>12.4f}")

    best = min(test_errors, key=test_errors.get)
    print(f"\nBest degree on the test set: {best}")
    print("Note: the training error keeps dropping, while the test error eventually goes back up.")

    # With far more data, the same flexible model behaves better
    x_big, y_big = generate(400)
    e_tr, e_te = evaluate_degree(12, x_big[:200], y_big[:200], x_big[200:], y_big[200:])
    print(f"\nDegree 12 with 200 training points: train MSE {e_tr:.4f}, test MSE {e_te:.4f}")
    print("With more data, a flexible model has less room to memorize the noise.")


if __name__ == "__main__":
    main()