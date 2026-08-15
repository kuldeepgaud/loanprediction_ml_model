

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler


def preprocessing(df):

    # =====================================================
    # Step 1: Remove duplicates
    # =====================================================
    df = df.drop_duplicates().copy()

    # =====================================================
    # Step 2: Separate features and target
    # =====================================================
    X = df.drop(columns=["loan_status"])
    y = df["loan_status"]

    # =====================================================
    # Step 3: Identify column types
    # =====================================================
    categorical_columns = X.select_dtypes(
        include=["object", "category"]
    ).columns

    numerical_columns = X.select_dtypes(
        include=["int64", "float64", "int32", "float32"]
    ).columns

    # =====================================================
    # Step 4: Numerical pipeline
    # =====================================================
    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", MinMaxScaler())
        ]
    )

    # =====================================================
    # Step 5: Categorical pipeline
    # =====================================================
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ))
        ]
    )

    # =====================================================
    # Step 6: Column Transformer
    # =====================================================
    preprocessor = ColumnTransformer(
        transformers=[
            ("numerical", numerical_pipeline, numerical_columns),
            ("categorical", categorical_pipeline, categorical_columns)
        ]
    )

    # =====================================================
    # Step 7: Train-test split
    # =====================================================
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=42,
        stratify=y
    )

    # =====================================================
    # Step 8: Fit preprocessing only on training data
    # =====================================================
    X_train = preprocessor.fit_transform(X_train)

    # =====================================================
    # Step 9: Transform test data
    # =====================================================
    X_test = preprocessor.transform(X_test)

    return X_train, X_test, y_train, y_test