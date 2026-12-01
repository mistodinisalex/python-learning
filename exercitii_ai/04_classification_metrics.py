# EXERCISE 4 - Classification metrics from scratch (and why "accuracy" can be misleading)
#
# The idea in plain language:
# A model that detects fraud has to be judged fairly. If only 2% of transactions are fraud,
# a "model" that always says "not fraud" scores 98% accuracy and is completely useless.
# That is why several measures are used, and they all start from four numbers:
#   TP = frauds caught            FP = false alarms (good transactions flagged as fraud)
#   FN = frauds missed            TN = good transactions left alone
#
# Task:
# 1. confusion_matrix(y_true, y_pred) -> (tp, fp, fn, tn), in a single pass over the lists.
# 2. accuracy  = (tp + tn) / total
#    precision = tp / (tp + fp)   "when I raise an alarm, how often am I right?"
#    recall    = tp / (tp + fn)   "of all the frauds, how many did I catch?"
#    f1        = harmonic mean of precision and recall: 2 * p * r / (p + r)
#    Watch out for division by zero (e.g. when the model raises no alarms at all).
# 3. Evaluate two models on the same data: a naive one (always "not fraud") and one that
#    catches some of the frauds but also raises false alarms.
# 4. Print all the metrics and explain, in your own comments, why the naive model looks good
#    on accuracy but is useless on recall.
# 5. Bonus: compare your results with sklearn.metrics.

import numpy as np

rng = np.random.default_rng(1)


def confusion_matrix(y_true, y_pred):
    tp = fp = fn = tn = 0
    for actual, predicted in zip(y_true, y_pred):
        if actual == 1 and predicted == 1:
            tp += 1
        elif actual == 0 and predicted == 1:
            fp += 1
        elif actual == 1 and predicted == 0:
            fn += 1
        else:
            tn += 1
    return tp, fp, fn, tn


def safe_divide(a, b):
    return a / b if b != 0 else 0.0


def metrics(y_true, y_pred):
    tp, fp, fn, tn = confusion_matrix(y_true, y_pred)
    accuracy = safe_divide(tp + tn, tp + fp + fn + tn)
    precision = safe_divide(tp, tp + fp)
    recall = safe_divide(tp, tp + fn)
    f1 = safe_divide(2 * precision * recall, precision + recall)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1}


def show(name, m):
    print(f"\n{name}")
    print(f"  TP={m['tp']}  FP={m['fp']}  FN={m['fn']}  TN={m['tn']}")
    print(f"  accuracy={m['accuracy']:.3f}  precision={m['precision']:.3f}  "
          f"recall={m['recall']:.3f}  f1={m['f1']:.3f}")


def main():
    n = 1000
    # 2% fraud
    y_true = (rng.random(n) < 0.02).astype(int)

    # Naive model: never raises an alarm
    y_naive = np.zeros(n, dtype=int)

    # "Real" model: catches ~70% of frauds and falsely flags ~3% of the good transactions
    y_model = np.where(
        y_true == 1,
        (rng.random(n) < 0.70).astype(int),
        (rng.random(n) < 0.03).astype(int),
    )

    print(f"Transactions: {n}, actual frauds: {int(y_true.sum())}")
    show("Naive model (always 'not fraud')", metrics(y_true, y_naive))
    show("Model that catches frauds", metrics(y_true, y_model))

    # Cross-check with the library
    from sklearn.metrics import precision_score, recall_score, f1_score
    print("\nCross-check with sklearn for the second model:")
    print(f"  precision={precision_score(y_true, y_model):.3f}  "
          f"recall={recall_score(y_true, y_model):.3f}  f1={f1_score(y_true, y_model):.3f}")


if __name__ == "__main__":
    main()