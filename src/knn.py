# Zahra - K-Nearest Neighbors
# use data_preprocessing.py to load and clean the data, and create a preprocessing pipeline

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict
from data_preprocessing import load_and_clean_data, create_preprocessing_pipeline, simulate_missing, NaiveBayesImputer, NUMERIC_COLS
from pathlib import Path
from sklearn.metrics import confusion_matrix, classification_report

def create_knn_pipeline(X, n_neighbors=5, imputation_method="simple"):
    steps = []

    if imputation_method == "naive_bayes":
        steps.append((
            "nb_imputer",
            NaiveBayesImputer(numeric_cols=NUMERIC_COLS)
        ))
    elif imputation_method != "simple":
        raise ValueError("Unknown imputation method")

    steps.extend([
        ("preprocessor", create_preprocessing_pipeline(X)),
        ("classifier", KNeighborsClassifier(
            n_neighbors=n_neighbors,
            weights="distance"
        ))
    ])

    return Pipeline(steps)

def evaluate_knn(X, y, n_neighbors=5, print_results=True):
    knn_pipeline = create_knn_pipeline(X, n_neighbors)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    scoring = ["accuracy", "precision", "recall", "f1"]
    scores = cross_validate(knn_pipeline, X, y, cv=cv, scoring=scoring)

    results = {metric: scores[f"test_{metric}"] for metric in scoring}

    if print_results:
        print(f"KNN baseline performance (k={n_neighbors}):")
        for metric, values in results.items():
            print(f"{metric}: {np.mean(values):.4f} (+/- {np.std(values):.4f})")

    return results

def analyze_knn(X, y, n_neighbors=5):
    # 1. mean +/- std of each metric across the 5 folds
    results = evaluate_knn(X, y, n_neighbors=n_neighbors, print_results=False)
    summary = pd.DataFrame({
        "mean": {m: np.mean(v) for m, v in results.items()},
        "std":  {m: np.std(v)  for m, v in results.items()},
    })
    print(f"KNN (k={n_neighbors}) metric summary:")
    print(summary.round(4))

    # 2. out-of-fold predictions for every sample, so each prediction
    #    comes from a model that never saw that sample
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_pred = cross_val_predict(create_knn_pipeline(X, n_neighbors), X, y, cv=cv)

    print("\nConfusion matrix (rows = true, cols = predicted):")
    print(confusion_matrix(y, y_pred))

    print("\nPer-class report:")
    print(classification_report(y, y_pred, digits=4))

# missing data experiment
# default seed = 0
def run_missing_data_experiment(X, y, fractions=(0, 0.1, 0.2, 0.3), seed=0, n_neighbors=5):
    rows = []
    for fraction in fractions:
        X_miss = simulate_missing(X, fraction, random_state=seed)
        results = evaluate_knn(X_miss, y, n_neighbors=n_neighbors, print_results=False)

        row = {"fraction_missing": fraction}
        for metric, values in results.items():
            row[f"{metric}_mean"] = np.mean(values)
            row[f"{metric}_std"] = np.std(values)
        rows.append(row)

    return pd.DataFrame(rows)


if __name__ == "__main__":
    X, y = load_and_clean_data()

    # baseline k-fold
    evaluate_knn(X, y)
    analyze_knn(X, y)

    # missing data experiment
    results = run_missing_data_experiment(X, y)
    print("\nKNN vs. additional missing data:")
    print(results.round(4).to_string(index=False))

    # save the missing data results
    project_root = Path(__file__).resolve().parent.parent
    output_dir = project_root / "data" / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "knn_missing_results.csv"

    results.to_csv(output_path, index=False)

    print(f"Results saved to: {output_path}")
