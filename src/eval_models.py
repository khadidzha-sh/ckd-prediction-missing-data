# K - removing patient information and evaluating KNN, LR, LDA performance with such data
# from knn import evaluate_knn
from logistic_regression import create_logreg_pipeline
from lda import create_lda_pipeline
from data_preprocessing import load_and_clean_data, create_preprocessing_pipeline, simulate_missing

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def eval_random():
    X, y = load_and_clean_data()

    models = {"Logistic Regression": create_logreg_pipeline(X), "LDA": create_lda_pipeline(X)}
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
                    results.append({"model": name, "fold": fold+1, "missing fraction": fraction, "seed": seed, "accuracy": accuracy_score(y_test, y_pred), "precision": precision_score(y_test, y_pred, zero_division=0), "recall": recall_score(y_test, y_pred, zero_division=0), "f1": f1_score(y_test, y_pred, zero_division=0)})

    results_df = pd.DataFrame(results)
    return results_df

if __name__ == "__main__":
    results = eval_random()
    print(results.groupby(["model", "missing fraction"])[["accuracy", "precision", "recall", "f1"]].mean().round(4))

        


