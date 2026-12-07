# K - removing patient information and evaluating KNN, LR, LDA performance with such data
from knn import create_knn_pipeline
from logistic_regression import create_logreg_pipeline
from lda import create_lda_pipeline
from data_preprocessing import load_and_clean_data, create_preprocessing_pipeline, simulate_missing

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# helper function
def calculate_metrics(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0)}

def eval_random(X, y, models):
    missing_fractions = [0.0, 0.1, 0.2, 0.3]
    random_seeds = [42, 123, 456, 789, 101]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = []

    for fold, (train_ind, test_ind) in enumerate(cv.split(X, y)):
        X_train = X.iloc[train_ind]
        X_test = X.iloc[test_ind]
        y_train = y.iloc[train_ind]
        y_test = y.iloc[test_ind]
        
        # training
        for name, model in models.items():
            model.fit(X_train, y_train)

        # generating missing data
        for fraction in missing_fractions:
            seeds = [42] if fraction == 0 else random_seeds

            for seed in seeds:
                X_missing = simulate_missing(X_test, fraction_missing=fraction, random_state=seed)
                
                # evaluate on the same data
                for name, model in models.items():
                    y_pred = model.predict(X_missing)
                    metrics = calculate_metrics(y_test, y_pred)
                    results.append({"model": name, "fold": fold+1, "missing fraction": fraction, "seed": seed, **metrics})

    results_df = pd.DataFrame(results)
    return results_df

def eval_specific(X, y, models):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = []

    for fold, (train_ind, test_ind) in enumerate(cv.split(X, y)):
        X_train = X.iloc[train_ind]
        X_test = X.iloc[test_ind]
        y_train = y.iloc[train_ind]
        y_test = y.iloc[test_ind]
        
        # training
        for name, model in models.items():
            model.fit(X_train, y_train)
            # Baseline predictions
            baseline_pred = model.predict(X_test)

            baseline_accuracy = accuracy_score(y_test, baseline_pred)
            baseline_recall = recall_score(y_test, baseline_pred)

            # removing 1 feature at a time
            for feature in X.columns:
                X_missing = X_test.copy()
                X_missing[feature] = np.nan
                y_pred = model.predict(X_missing)
                accuracy = accuracy_score(y_test, y_pred)
                recall = recall_score(y_test, y_pred)
                
                metrics = calculate_metrics(y_test, y_pred)
                results.append({"model": name, "fold": fold+1, "missing feature": feature, "baseline_accuracy": baseline_accuracy, "accuracy": accuracy,
                    "accuracy_drop": baseline_accuracy - accuracy,
                    "baseline_recall": baseline_recall,
                    "recall": recall,
                    **metrics,
                    "recall_drop": baseline_recall - recall})
                
    results_df = pd.DataFrame(results)
    return results_df

# comparing our original imputation with Naive Bayes imputation for each model
def compare_imputation_methods(X, y):
    models = {
        "KNN + Simple": create_knn_pipeline(
            X, imputation_method="simple"),
        "KNN + Naive Bayes": create_knn_pipeline(
            X, imputation_method="naive_bayes"),
        "LogReg + Simple": create_logreg_pipeline(
            X, imputation_method="simple"),
        "LogReg + Naive Bayes": create_logreg_pipeline(
            X, imputation_method="naive_bayes"),
        "LDA + Simple": create_lda_pipeline(
            X, imputation_method="simple"),
        "LDA + Naive Bayes": create_lda_pipeline(
            X, imputation_method="naive_bayes")
    }

    random_results = eval_random(X, y, models)
    specific_results = eval_specific(X, y, models)

    return random_results, specific_results

if __name__ == "__main__":
    X, y = load_and_clean_data()
    random_results, specific_results = compare_imputation_methods(X, y)

    random_summary = random_results.groupby(["model", "missing fraction"])[["accuracy", "precision", "recall", "f1"]].mean()

    print("\nRandom Missingness Comparison:")
    print(random_summary.round(4).to_string())

    specific_summary = specific_results.groupby(["model", "missing feature"])[["accuracy", "precision", "recall", "f1","accuracy_drop", "recall_drop"]].mean()

    for  model_name in specific_summary.index.get_level_values("model").unique():
        print(f"\n--- {model_name} ---")

        model_results = specific_summary.loc[model_name]

        print(
            model_results.sort_values("accuracy_drop", ascending=False).round(4).to_string())

        


