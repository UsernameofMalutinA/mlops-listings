import os
import pickle
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import boto3
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


NUMERIC_FEATURES = [
    "latitude",
    "longitude",
    "accommodates",
    "bathrooms",
    "bedrooms",
    "beds",
    "minimum_nights",
]
CATEGORICAL_FEATURES = ["neighbourhood_cleansed", "property_type", "room_type"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_listings(bucket: str, key: str, endpoint_url: str, region: str) -> pd.DataFrame:
    s3 = boto3.client("s3", endpoint_url=endpoint_url, region_name=region)
    response = s3.get_object(Bucket=bucket, Key=key)
    with closing(response["Body"]) as body:
        return pd.read_csv(body)


def build_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), NUMERIC_FEATURES),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])
    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", RandomForestRegressor(
            n_estimators=100,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=-1,
        )),
    ])


def save_model(pipeline: Pipeline, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp_dir:
        temp_path = Path(temp_dir) / path.name
        with temp_path.open("wb") as file:
            pickle.dump(pipeline, file)
        temp_path.replace(path)


def main() -> None:
    bucket = os.getenv("S3_BUCKET", "mlops26-course-bucket")
    key = os.getenv("S3_KEY", "prepared/listings.csv")
    endpoint_url = os.getenv("S3_ENDPOINT_URL", "https://storage.yandexcloud.net")
    region = os.getenv("AWS_DEFAULT_REGION", "ru-central1")
    model_path = Path(os.getenv("MODEL_PATH", "model.pkl"))

    print(f"Reading s3://{bucket}/{key}")
    listings = load_listings(bucket, key, endpoint_url, region)
    data = listings.drop_duplicates().reset_index(drop=True)
    print(f"Removed duplicate rows: {len(listings) - len(data)}")

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(data, groups=data["listing_id"]))
    train = data.iloc[train_idx]
    test = data.iloc[test_idx]
    print(f"Train: {len(train)} rows, {train['listing_id'].nunique()} listings")
    print(f"Test: {len(test)} rows, {test['listing_id'].nunique()} listings")

    pipeline = build_pipeline()
    pipeline.fit(train[FEATURES], train["price"])
    predictions = pipeline.predict(test[FEATURES])
    print(f"Test MAE: {mean_absolute_error(test['price'], predictions):.2f}")

    save_model(pipeline, model_path)
    print(f"Saved model to {model_path}")


if __name__ == "__main__":
    main()
