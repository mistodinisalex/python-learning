# EXERCISE 7 - A complete scikit-learn workflow: preparation, training, comparison, interpretation
#
# The idea in plain language:
# Once you understand how things work inside (exercises 2-6), in practice you use the library.
# The important part is discipline: data preparation is learned ONLY from the training set and then
# applied to the test set (otherwise you get "information leakage" and fake results).
# A "Pipeline" chains the steps into a single object and prevents that mistake.
#
# Task:
# 1. Generate synthetic data with numeric columns (age, income, debt, job_tenure) and one
#    categorical column (contract_type). Target: "default" (0/1), with ~15% positives.
# 2. Build a ColumnTransformer: StandardScaler on the numeric columns, OneHotEncoder on the
#    categorical one.
# 3. Create two Pipelines: preprocessing + LogisticRegression and preprocessing + RandomForest.
#    Use class_weight="balanced" to compensate for the class imbalance.
# 4. Compare them with stratified cross-validation (5 folds), F1 score.
# 5. Fit the better model on the whole training set and evaluate it ONCE on the held-out test
#    set, with classification_report.
# 6. Print the importance of each column (RandomForest.feature_importances_), using the real
#    column names produced after the transformation (get_feature_names_out).
# Question to think about: why don't we use accuracy as the score here? (see exercise 4)

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

rng = np.random.default_rng(11)

NUMERIC = ["age", "income", "debt", "job_tenure"]
CATEGORICAL = ["contract_type"]


def generate_data(n=2000):
    df = pd.DataFrame({
        "age": rng.integers(21, 65, n),
        "income": rng.normal(6000, 1800, n).clip(2000),
        "debt": rng.uniform(0, 40000, n),
        "job_tenure": rng.uniform(0, 25, n),
        "contract_type": rng.choice(["permanent", "fixed_term", "freelance"], n, p=[0.6, 0.25, 0.15]),
    })
    z = (-3.0
         + 0.00006 * df["debt"]
         - 0.0004 * (df["income"] - 6000)
         - 0.04 * df["job_tenure"]
         + 0.9 * (df["contract_type"] == "freelance")
         + 0.5 * (df["contract_type"] == "fixed_term"))
    p = 1 / (1 + np.exp(-z))
    df["default"] = (rng.random(n) < p).astype(int)
    return df


def build_preprocessing():
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])


def main():
    df = generate_data()
    X, y = df[NUMERIC + CATEGORICAL], df["default"]
    print(f"Default rate: {y.mean():.1%}")

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)

    models = {
        "logistic regression": Pipeline([
            ("prep", build_preprocessing()),
            ("model", LogisticRegression(class_weight="balanced", max_iter=1000)),
        ]),
        "random forest": Pipeline([
            ("prep", build_preprocessing()),
            ("model", RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                             min_samples_leaf=10, random_state=0)),
        ]),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    scores = {}
    print("\nCross-validation (F1, 5 folds):")
    for name, pipe in models.items():
        s = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="f1")
        scores[name] = s.mean()
        print(f"  {name:<20} {s.mean():.3f} (+/- {s.std():.3f})")

    best = max(scores, key=scores.get)
    print(f"\nChosen model: {best}. Final evaluation on the held-out test set:")
    pipe = models[best].fit(X_tr, y_tr)
    print(classification_report(y_te, pipe.predict(X_te), digits=3))

    # Column importance, always from the random forest
    rf = models["random forest"].fit(X_tr, y_tr)
    column_names = rf.named_steps["prep"].get_feature_names_out()
    importances = rf.named_steps["model"].feature_importances_
    print("Column importance (random forest):")
    for name, imp in sorted(zip(column_names, importances), key=lambda p: -p[1]):
        print(f"  {name:<34}{imp:.3f}")


if __name__ == "__main__":
    main()