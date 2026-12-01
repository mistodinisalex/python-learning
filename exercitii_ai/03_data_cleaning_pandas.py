# EXERCISE 3 - Cleaning and preparing data with pandas
#
# The idea in plain language:
# In real projects most of the work is not the model but the data: missing values, different
# spellings of the same thing, absurd values. A model trained on dirty data learns nonsense.
#
# Task:
# You have a table (generated below) of bank customers: age, monthly income, city, debt.
# The data is deliberately dirty. Write the cleaning steps:
# 1. Print how many values are missing in each column (df.isna().sum()).
# 2. Normalize the "city" column: strip whitespace and lowercase, so "Bucharest ",
#    "bucharest" and "BUCHAREST" become the same value.
# 3. Fill missing "income" values with the median per city (median, not mean: it is not
#    affected by extreme values).
# 4. Limit extreme "income" values with the IQR method: anything above Q3 + 1.5*IQR or below
#    Q1 - 1.5*IQR is clipped to those limits.
# 5. Create a new column, "debt_ratio" = debt / income.
# 6. Turn "city" into 0/1 columns (one-hot encoding) with pd.get_dummies.
# 7. Standardize the numeric columns (mean 0, standard deviation 1).
# 8. Print the table before and after.

import numpy as np
import pandas as pd

rng = np.random.default_rng(7)


def generate_table(n=200):
    cities = rng.choice(["Bucharest", "bucharest ", "CLUJ", "Cluj", "Iasi", "iasi"], n)
    df = pd.DataFrame({
        "age": rng.integers(21, 65, n).astype(float),
        "income": rng.normal(6000, 1800, n).round(0),
        "city": cities,
        "debt": rng.uniform(0, 30000, n).round(0),
    })
    # Make the data dirty: missing values and absurd values
    df.loc[rng.choice(n, 15, replace=False), "income"] = np.nan
    df.loc[rng.choice(n, 8, replace=False), "age"] = np.nan
    df.loc[[3, 50, 120], "income"] = [250000, 400000, 180000]   # impossible incomes
    return df


def clean(df):
    df = df.copy()

    df["city"] = df["city"].str.strip().str.lower()

    # Median income per city, used only on the rows where income is missing
    city_median = df.groupby("city")["income"].transform("median")
    df["income"] = df["income"].fillna(city_median)
    df["age"] = df["age"].fillna(df["age"].median())

    # IQR method for extreme values
    q1, q3 = df["income"].quantile(0.25), df["income"].quantile(0.75)
    iqr = q3 - q1
    df["income"] = df["income"].clip(lower=q1 - 1.5 * iqr, upper=q3 + 1.5 * iqr)

    df["debt_ratio"] = df["debt"] / df["income"]
    return df


def prepare_for_model(df):
    df = pd.get_dummies(df, columns=["city"], dtype=int)
    numeric = ["age", "income", "debt", "debt_ratio"]
    df[numeric] = (df[numeric] - df[numeric].mean()) / df[numeric].std()
    return df


def main():
    raw = generate_table()
    print("=== BEFORE ===")
    print("Missing values:\n", raw.isna().sum().to_string())
    print("\nDistinct cities:", sorted(raw["city"].unique()))
    print(f"Max income: {raw['income'].max():,.0f}")

    cleaned = clean(raw)
    print("\n=== AFTER CLEANING ===")
    print("Missing values:\n", cleaned.isna().sum().to_string())
    print("\nDistinct cities:", sorted(cleaned["city"].unique()))
    print(f"Max income: {cleaned['income'].max():,.0f}")

    final = prepare_for_model(cleaned)
    print("\n=== READY FOR A MODEL ===")
    print(final.head().round(2).to_string())
    print("\nMean of the numeric columns (should be ~0):")
    print(final[["age", "income", "debt", "debt_ratio"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()