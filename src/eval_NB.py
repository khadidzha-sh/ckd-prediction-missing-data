# K - evaluating how well Naive Bayes performs with missing data
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from data_preprocessing import load_and_clean_data, NaiveBayesImputer, NUMERIC_COLS


def evaluate_imputation(X, y):
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    random_seeds = [42, 123, 456, 789, 101]
    fraction_missing = 0.30

    # Only evaluate categorical features
    categorical_cols = [
        col for col in X.columns
        if col not in NUMERIC_COLS
    ]

    results = []

    for fold, (train_idx, test_idx) in enumerate(cv.split(X, y)):
        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]

        # Fit Naive Bayes using training records only
        nb_imputer = NaiveBayesImputer(
            numeric_cols=NUMERIC_COLS
        )
        nb_imputer.fit(X_train)

        for feature_idx, feature in enumerate(categorical_cols):

            # Determine most frequent training value
            observed_train = X_train[feature].dropna()

            if observed_train.empty:
                continue

            most_frequent = observed_train.mode().iloc[0]

            # Only hide values that are originally present
            available_positions = np.flatnonzero(
                X_test[feature].notna().to_numpy()
            )

            if len(available_positions) == 0:
                continue

            for seed in random_seeds:
                rng = np.random.default_rng(
                    seed + fold * 1000 + feature_idx * 100
                )

                n_remove = round(
                    fraction_missing * len(available_positions)
                )

                if n_remove == 0:
                    continue

                chosen_positions = rng.choice(
                    available_positions,
                    size=n_remove,
                    replace=False
                )

                # Save original values for comparison
                actual_values = X_test[feature].iloc[
                    chosen_positions
                ].to_numpy()

                # Hide the selected values
                X_missing = X_test.copy()

                X_missing.iloc[
                    chosen_positions,
                    X_missing.columns.get_loc(feature)
                ] = np.nan

                # Method 1: Simple imputation
                simple_predictions = np.full(
                    n_remove,
                    most_frequent
                )

                # Method 2: Naive Bayes imputation
                X_nb = nb_imputer.transform(X_missing)

                nb_predictions = X_nb[feature].iloc[
                    chosen_positions
                ].to_numpy()

                # Compare against original values
                simple_accuracy = np.mean(
                    simple_predictions == actual_values
                )

                nb_accuracy = np.mean(
                    nb_predictions == actual_values
                )

                results.append({
                    "fold": fold + 1,
                    "seed": seed,
                    "feature": feature,
                    "n_hidden": n_remove,
                    "simple_accuracy": simple_accuracy,
                    "nb_accuracy": nb_accuracy,
                    "improvement": nb_accuracy - simple_accuracy
                })

    return pd.DataFrame(results)


if __name__ == "__main__":
    X, y = load_and_clean_data()
    for feature in ["su", "ba", "pcc", "dm", "htn", "sg"]:
        print(f"\n{feature}")
        print(X[feature].value_counts(normalize=True, dropna=True))

    results = evaluate_imputation(X, y)

    # First average repeated masks within each fold
    fold_results = results.groupby(
        ["feature", "fold"]
    )[["simple_accuracy", "nb_accuracy"]].mean().reset_index()

    # Then average across the five folds
    summary = fold_results.groupby("feature")[
        ["simple_accuracy", "nb_accuracy"]
    ].mean()

    summary["improvement"] = (
        summary["nb_accuracy"] - summary["simple_accuracy"]
    )

    # Convert to percentages for readability
    summary = summary * 100

    # Sort by Naive Bayes improvement
    summary = summary.sort_values(
        "improvement",
        ascending=False
    )

    print("\n=== IMPUTATION ACCURACY COMPARISON (%) ===")
    print(summary.round(2).to_string())

    # Overall average across evaluated features
    print("\n=== AVERAGE ACROSS FEATURES ===")
    print(summary.mean().round(2))
