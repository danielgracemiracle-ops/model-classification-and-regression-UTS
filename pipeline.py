# ==============================
# IMPORT LIBRARY
# ==============================
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer

from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error

import mlflow
import mlflow.sklearn


# ==============================
# DATA INGESTION
# ==============================
def load_data():
    X = pd.read_csv("A.csv")
    y = pd.read_csv("A_targets.csv")

    df = pd.concat([X, y], axis=1)

    # cleaning
    df.columns = df.columns.str.strip()
    df = df.loc[:, ~df.columns.duplicated()]

    return df


# ==============================
# PREPROCESSING
# ==============================
from sklearn.preprocessing import OneHotEncoder

def preprocess_data(df):
    # handle missing (FIX warning)
    df['extracurricular_involvement'] = df['extracurricular_involvement'].fillna(
        df['extracurricular_involvement'].mode()[0]
    )

    # drop ID
    df = df.drop(columns=['Student_ID'])

    # split target
    X = df.drop(columns=['placement_status', 'salary_lpa'])
    y_class = df['placement_status']
    y_reg = df['salary_lpa']

    # categorical & numerical
    cat_cols = X.select_dtypes(include=['object']).columns
    num_cols = X.select_dtypes(exclude=['object']).columns

    # preprocessing pipeline (FIX ERROR)
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), num_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols)
    ])

    return X, y_class, y_reg, preprocessor


# ==============================
# TRAIN PIPELINE
# ==============================
def train_pipeline(X, y_class, y_reg, preprocessor):

    # split
    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
        X, y_class, test_size=0.2, random_state=42, stratify=y_class
    )

    X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
        X, y_reg, test_size=0.2, random_state=42
    )

    # =====================
    # CLASSIFICATION PIPELINE
    # =====================
    clf_pipeline = Pipeline([
        ('preprocessing', preprocessor),
        ('model', LogisticRegression(max_iter=1000))
    ])

    clf_pipeline.fit(X_train_c, y_train_c)
    pred_c = clf_pipeline.predict(X_test_c)

    acc = accuracy_score(y_test_c, pred_c)

    # =====================
    # REGRESSION PIPELINE
    # =====================
    reg_pipeline = Pipeline([
        ('preprocessing', preprocessor),
        ('model', LinearRegression())
    ])

    reg_pipeline.fit(X_train_r, y_train_r)
    pred_r = reg_pipeline.predict(X_test_r)

    mae = mean_absolute_error(y_test_r, pred_r)
    rmse = np.sqrt(mean_squared_error(y_test_r, pred_r))

    return clf_pipeline, reg_pipeline, acc, mae, rmse


# ==============================
# MAIN (MLFLOW TRACKING)
# ==============================
def main():

    df = load_data()
    X, y_class, y_reg, preprocessor = preprocess_data(df)

    with mlflow.start_run():

        clf_model, reg_model, acc, mae, rmse = train_pipeline(
            X, y_class, y_reg, preprocessor
        )

        # =====================
        # LOG METRICS
        # =====================
        mlflow.log_metric("accuracy_classification", acc)
        mlflow.log_metric("mae_regression", mae)
        mlflow.log_metric("rmse_regression", rmse)

        # =====================
        # LOG MODEL
        # =====================
        mlflow.sklearn.log_model(clf_model, "classification_model")
        mlflow.sklearn.log_model(reg_model, "regression_model")

        # =====================
        # SAVE MODEL
        # =====================
        joblib.dump(clf_model, "model_classification.pkl")
        joblib.dump(reg_model, "model_regression.pkl")

        print("✅ Training selesai!")
        print("Accuracy:", acc)
        print("MAE:", mae)
        print("RMSE:", rmse)


# ==============================
# RUN
# ==============================
if __name__ == "__main__":
    main()