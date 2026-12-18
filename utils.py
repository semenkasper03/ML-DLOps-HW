import os

import boto3
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


NUMERIC_FEATURES = [
    "latitude", "longitude", "accommodates", "bathrooms", "bedrooms", "beds",
    "minimum_nights",
]
CATEGORICAL_FEATURES = [
    "neighbourhood_cleansed", "property_type", "room_type",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def read_csv_from_s3(bucket=None, key=None):
    load_dotenv()
    client = boto3.client(
        "s3",
        endpoint_url=os.getenv("S3_ENDPOINT_URL", "https://storage.yandexcloud.net"),
        region_name=os.getenv("AWS_DEFAULT_REGION", "ru-central1"),
    )
    response = client.get_object(
        Bucket=bucket or os.getenv("S3_BUCKET", "mlops26-course-bucket"),
        Key=key or os.getenv("S3_KEY", "prepared/listings.csv"),
    )
    with response["Body"] as body:
        return pd.read_csv(body, low_memory=False)


def read_csv_local(path):
    return pd.read_csv(path, low_memory=False)


def prepare_data(raw):
    data = raw.drop_duplicates().copy()
    price = pd.to_numeric(data["price"], errors="coerce")
    valid = np.isfinite(price) & (price > 0) & data["listing_id"].notna()
    data = data.loc[valid].reset_index(drop=True)
    X = data[FEATURES].copy()
    for column in NUMERIC_FEATURES:
        X[column] = pd.to_numeric(X[column], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )
    for column in CATEGORICAL_FEATURES:
        X[column] = X[column].where(X[column].notna(), np.nan).astype(object)
    return X, pd.to_numeric(data["price"]).astype(float), data["listing_id"].copy()


def split_data(X, y, groups):
    # Все снимки одного объявления остаются в одной части.
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train, test = next(splitter.split(X, y, groups=groups))
    return X.iloc[train].copy(), X.iloc[test].copy(), y.iloc[train].copy(), y.iloc[test].copy()


def build_preprocessor():
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ], remainder="drop")


def build_pipeline(n_estimators=160, min_samples_leaf=2, max_depth=None):
    forest = RandomForestRegressor(
        n_estimators=n_estimators, min_samples_leaf=min_samples_leaf, max_depth=max_depth,
        max_features=0.8, random_state=42, n_jobs=-1,
    )
    # Логарифм уменьшает асимметрию цены; predict вернёт исходную шкалу.
    model = TransformedTargetRegressor(
        regressor=forest, func=np.log1p, inverse_func=np.expm1,
    )
    return Pipeline([("preprocessor", build_preprocessor()), ("model", model)])


def evaluate(y, predictions):
    return {
        "MAE": float(mean_absolute_error(y, predictions)),
        "RMSE": float(np.sqrt(mean_squared_error(y, predictions))),
        "R2": float(r2_score(y, predictions)),
    }
