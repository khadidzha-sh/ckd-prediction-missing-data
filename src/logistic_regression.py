# Amanda - Logistic Regression
# use data_preprocessing.py to load and clean the data, and create a preprocessing pipeline

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from data_preprocessing import load_and_clean_data, create_preprocessing_pipeline, simulate_missing, NaiveBayesImputer, NUMERIC_COLS
from pathlib import Path

def create_logreg_pipeline(X, imputation_method="simple"):
    steps = []

    if imputation_method == "naive_bayes":
        steps.append(("nb_imputer", NaiveBayesImputer(numeric_cols=NUMERIC_COLS)))
    elif imputation_method != "simple":
        raise ValueError("Unknown imputation method")

    steps.extend([
        ("preprocessor", create_preprocessing_pipeline(X)),
        ("classifier", LogisticRegression(max_iter=1000, random_state=42))])

    return Pipeline(steps)

def evaluate_logreg(X, y, print_results=True):
    logreg_pipeline = create_logreg_pipeline(X)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    scoring=["accuracy", "precision", "recall", "f1"]
    scores = cross_validate(logreg_pipeline, X, y, cv=cv, scoring=scoring)

    results = {metric: scores[f"test_{metric}"] for metric in scoring}

    if print_results:
        print("Logistic Regression baseline performance:")
        for metric, values in results.items():
            print(f"{metric}: {np.mean(values):.4f} (+/- {np.std(values):.4f})")

    return results

# missing data experiment
# default seed = 0
def run_missing_data_experiment(X, y, fractions=(0, 0.1, 0.2, 0.3), seed=0):
    rows = []
    for fraction in fractions:
        X_miss = simulate_missing(X, fraction, random_state=seed)
        results = evaluate_logreg(X_miss, y, print_results=False)

        row = {"fraction_missing": fraction}
        for metric, values in results.items():
            row[f"{metric}_mean"] = np.mean(values)
            row[f"{metric}_std"] = np.std(values)
        rows.append(row)

    return pd.DataFrame(rows)
        

if __name__ == "__main__":
    X, y = load_and_clean_data()

    # baseline k-fold
    evaluate_logreg(X, y)

    # missing data experiment
    results = run_missing_data_experiment(X, y)
    print("\nLogistic Regression vs. additional missing data:")
    print(results.round(4).to_string(index=False))
    
    # save the missing data results
    project_root = Path(__file__).resolve().parent.parent
    output_dir = project_root / "data" / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "logreg_missing_results.csv"

    results.to_csv(output_path, index=False)

    print(f"Results saved to: {output_path}")