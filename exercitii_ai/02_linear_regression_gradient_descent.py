# EXERCISE 2 - Linear regression from scratch, with gradient descent
#
# The idea in plain language:
# "Training" a model means finding the numbers (the weights) that make its predictions as good
# as possible. The procedure: start with arbitrary weights, measure how wrong the predictions are
# (the error), work out which direction to move the weights so the error shrinks (the gradient),
# and take a small step that way. Repeat thousands of times. That is gradient descent, and the same
# principle trains huge neural networks.
#
# Task:
# You have synthetic apartment data: area, number of rooms, age -> price.
# 1. Standardize the input columns (subtract the mean, divide by the standard deviation) so they
#    are all on the same scale. Without this, gradient descent converges very slowly.
# 2. Add a column of ones (for the free term, the "bias").
# 3. Implement gradient descent:  w = w - learning_rate * gradient
#    where gradient = (2 / n) * X.T @ (X @ w - y)   (the gradient of the mean squared error).
# 4. Print the error (MSE) every 50 iterations; it should drop fast, then level off.
# 5. Compare your weights with the exact solution from np.linalg.lstsq.
# 6. Print the mean absolute error in RON and a few predictions.
# Question to think about: what happens if the learning rate is too large (e.g. 1.5)? Try it.

import numpy as np

rng = np.random.default_rng(42)  # fixed seed: identical results on every run


def generate_data(n=300):
    area = rng.uniform(30, 120, n)
    rooms = rng.integers(1, 5, n)
    age = rng.uniform(0, 50, n)
    noise = rng.normal(0, 8000, n)
    price = 1500 * area + 6000 * rooms - 400 * age + 20000 + noise
    X = np.column_stack([area, rooms, age])
    return X, price


def standardize(X, mean=None, std=None):
    if mean is None:
        mean, std = X.mean(axis=0), X.std(axis=0)
    return (X - mean) / std, mean, std


def mse(y_true, y_pred):
    return float(np.mean((y_true - y_pred) ** 2))


def gradient_descent(X, y, learning_rate=0.1, iterations=300, print_every=50):
    n, k = X.shape
    w = np.zeros(k)
    for i in range(iterations + 1):
        predictions = X @ w
        if i % print_every == 0:
            print(f"  iteration {i:>4}: MSE = {mse(y, predictions):,.0f}")
        gradient = (2 / n) * X.T @ (predictions - y)
        w = w - learning_rate * gradient
    return w


def main():
    X_raw, y = generate_data()
    X_std, mean, std = standardize(X_raw)
    X = np.column_stack([np.ones(len(X_std)), X_std])   # column of ones for the bias

    print("Training with gradient descent:")
    w = gradient_descent(X, y, learning_rate=0.1, iterations=300)

    w_exact, *_ = np.linalg.lstsq(X, y, rcond=None)
    print("\nWeights (bias, area, rooms, age):")
    print("  gradient descent:", np.round(w, 1))
    print("  exact solution  :", np.round(w_exact, 1))

    predictions = X @ w
    print(f"\nMean absolute error: {np.mean(np.abs(y - predictions)):,.0f} RON")

    print("\nA few predictions (actual vs predicted):")
    for i in range(5):
        print(f"  area {X_raw[i, 0]:5.1f} sqm | actual {y[i]:>9,.0f} | predicted {predictions[i]:>9,.0f}")


if __name__ == "__main__":
    main()