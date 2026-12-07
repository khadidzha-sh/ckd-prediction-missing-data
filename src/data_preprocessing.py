# K
from ucimlrepo import fetch_ucirepo
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from pathlib import Path

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.naive_bayes import GaussianNB

NUMERIC_COLS = ["age", "bp", "bgr", "bu", "sc", "sod", "pot", "hemo", "pcv", "wbcc", "rbcc"]

def load_and_clean_data():
    # Load dataset from uci repository
    ckd = fetch_ucirepo(id=336)
    X = ckd.data.features.copy()
    y = ckd.data.targets.copy()

    df = X.copy()
    df["class"] = y.iloc[:, 0]
    # standardize missing values & remove whitespace
    df = df.replace(r"^\s*\?\s*$", np.nan, regex=True)
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].str.strip()
    
    # make sure numeric features are of numeric type
    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # standardize target labels: conver them to binary
    df["class"] = df["class"].map({"ckd": 1, "notckd": 0})
    # print(df["class"].value_counts(dropna=False))

    # separate features and labels
    X = df.drop(columns=["class"])
    y = df["class"]
    
    return X, y


# This function is to transform the data into a format our algorithms (KNN, Logistic Regression, LDA) can process
def create_preprocessing_pipeline(X):
    categorical_cols = [
        col for col in X.columns
        if col not in NUMERIC_COLS + ["class"]
    ]
    
    # preprocessing for numerical features
    numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())])

    # preprocessing for categorical features
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore",
                                sparse_output=False))])
    # combine both pipelines
    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, NUMERIC_COLS),
        ("cat", categorical_pipeline, categorical_cols)])
    
    return preprocessor

# A
# This function simulates additional missing data
# X - feature DataFrame
# fraction_missing - takes decimal values for percent missing (e.g. 0.1 for 10% missing, 0.2 for 20%, etc)
# features - can select specific features to remove from, default is 'features = None' where all features can have values removed
# random_state - allows seeding for reproducing experiments  
def simulate_missing(X, fraction_missing, features=None, random_state=None):
    rng = np.random.default_rng(random_state)
    X_out = X.copy() # copies so original X isn't modified
    cols = list(X.columns) if features is None else list(features)

    # create True/False grid - True meaning cell has a value (eligible for removal) 
    has_value = X_out[cols].notna().to_numpy()
    flat_idx = np.flatnonzero(has_value)

    # choose which values to remove
    n_remove = int(round(fraction_missing * flat_idx.size))
    chosen = rng.choice(flat_idx, size=n_remove, replace=False)

    # convert flat_idx back to row, col
    row_pos, col_pos = np.unravel_index(chosen, has_value.shape)

    # remove values
    for r, c in zip(row_pos, col_pos):
        X_out.iat[r, X_out.columns.get_loc(cols[c])] = np.nan

    return X_out


# K
class NaiveBayesImputer(BaseEstimator, TransformerMixin):
    def __init__(self, numeric_cols):
        self.numeric_cols = numeric_cols

    def fit(self, X, y=None):
        self.columns_ = X.columns.tolist()
        self.models_ = {}
        self.fallbacks_ = {}
        self.encoders_ = {}

        categorical_cols = [
            c for c in self.columns_
            if c not in self.numeric_cols]

        for target in categorical_cols:
            known = X[target].notna()

            if not known.any():
                continue

            # fallback 
            self.fallbacks_[target] = X.loc[known, target].mode().iloc[0]

            labels = X.loc[known, target]

            if labels.nunique() < 2:
                continue

            # convert feature values into discrete classes
            encoder = LabelEncoder()
            encoded_labels = encoder.fit_transform(labels)
            self.encoders_[target] = encoder

            # do not use the feature we are predicting
            predictors = X.drop(columns=[target])

            numeric = [
                c for c in predictors.columns
                if c in self.numeric_cols]
            categorical = [
                c for c in predictors.columns
                if c not in self.numeric_cols]

            # predictors for Naive Bayes
            prep = ColumnTransformer([
                ("num", Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler())]), numeric),

                ("cat", Pipeline([
                    ("imputer", SimpleImputer(
                        strategy="most_frequent")),
                    ("encoder", OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=False))]), categorical)])

            nb_model = Pipeline([("preprocessor", prep), ("classifier", GaussianNB())])

            nb_model.fit(predictors.loc[known], encoded_labels)
            self.models_[target] = nb_model

        return self

    def transform(self, X):
        X_out = X.copy()
        # ensure categorical columns can hold string predictions
        for col in self.columns_:
            if col not in self.numeric_cols:
                X_out[col] = X_out[col].astype(object)

        for target, fallback in self.fallbacks_.items():
            missing = X_out[target].isna()

            if not missing.any():
                continue

            if target in self.models_:
                predictors = X_out.loc[missing].drop(columns=[target])

                encoded_predictions = self.models_[target].predict(predictors)
                # convert the predicted classes back to original values
                predictions = self.encoders_[target].inverse_transform(encoded_predictions)
                X_out.loc[missing, target] = predictions

            else:
                X_out.loc[missing, target] = fallback

        return X_out

# K
if __name__ == "__main__":
    X, y = load_and_clean_data()

    # save the cleaned dataset
    df = X.copy()
    df["class"] = y

    project_root = Path(__file__).resolve().parent.parent
    output_dir = project_root / "data" / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "ckd_cleaned.csv"
   
    df.to_csv(output_path, index=False)

    print(f"Cleaned dataset saved to: {output_path}")
    