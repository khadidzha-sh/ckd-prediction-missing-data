# Khadidzha - Linear Discriminant Analysis
# use data_preprocessing.py to load and clean the data, and create a preprocessing pipeline

import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold, cross_validate
from data_preprocessing import load_and_clean_data, create_preprocessing_pipeline, NaiveBayesImputer, NUMERIC_COLS

# LDA pipeline
def create_lda_pipeline(X, imputation_method="simple"):

    steps = []

    if imputation_method == "naive_bayes":
        steps.append((
            "nb_imputer",
            NaiveBayesImputer(numeric_cols=NUMERIC_COLS)))
    elif imputation_method != "simple":
        raise ValueError("Unknown imputation method")

    steps.extend([
        ("preprocessor", create_preprocessing_pipeline(X)),
        ("classifier", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))])

    return Pipeline(steps)

# evaluate it with 5-fold
def evaluate_lda(X, y):
    lda_pipeline = create_lda_pipeline(X)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring=["accuracy", "precision", "recall", "f1"]
    scores = cross_validate(lda_pipeline, X, y, cv=cv, scoring=scoring)

    print("LDA baseline performance:")
    for metric in scoring:
        values = scores[f"test_{metric}"]
        print(f"{metric}: {np.mean(values):.4f} (+/- {np.std(values):.4f})")

if __name__ == "__main__":
    X, y = load_and_clean_data()

    evaluate_lda(X, y)