import pickle
from io import BytesIO
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api import app
from train import NUMERIC_FEATURES, build_pipeline, load_listings, save_model


@pytest.fixture(scope="module")
def features():
    return pd.DataFrame({
        "latitude": [40.71, 40.72, 40.73, 40.74],
        "longitude": [-73.99, -73.98, -73.97, -73.96],
        "accommodates": [2, 2, 3, 4],
        "bathrooms": [1.0, np.nan, 1.0, 2.0],
        "bedrooms": [1, 1, 2, 2],
        "beds": [1, 1, 2, 3],
        "minimum_nights": [1, 2, 2, 3],
        "neighbourhood_cleansed": ["East Village", "East Village", "Midtown", "Midtown"],
        "property_type": ["Apartment", "Apartment", "Apartment", "House"],
        "room_type": ["Private room", "Entire home/apt", "Entire home/apt", "Entire home/apt"],
    })


@pytest.fixture(scope="module")
def fitted_pipeline(features):
    pipeline = build_pipeline()
    pipeline.set_params(
        model__n_estimators=5,
        model__min_samples_leaf=1,
        model__n_jobs=1,
    )
    return pipeline.fit(features, [90.0, 120.0, 160.0, 220.0])


def test_load_listings_from_s3(monkeypatch):
    body = BytesIO(b"listing_id,price\n101,90.0\n102,120.0\n")
    s3 = Mock()
    s3.get_object.return_value = {"Body": body}
    monkeypatch.setattr("train.boto3.client", Mock(return_value=s3))

    data = load_listings(
        "test-bucket", "listings.csv",
        "https://storage.yandexcloud.net", "ru-central1",
    )

    s3.get_object.assert_called_once_with(Bucket="test-bucket", Key="listings.csv")
    pd.testing.assert_frame_equal(data, pd.DataFrame({
        "listing_id": [101, 102],
        "price": [90.0, 120.0],
    }))


def test_pipeline_transforms_and_predicts(fitted_pipeline, features):
    test_features = features.copy()
    test_features.loc[0, "property_type"] = "Unseen property type"

    preprocessor = fitted_pipeline.named_steps["preprocessor"]
    transformed = preprocessor.transform(test_features)
    imputed = preprocessor.named_transformers_["numeric"].transform(
        test_features[NUMERIC_FEATURES]
    )
    predictions = fitted_pipeline.predict(test_features)

    assert transformed.shape[0] == len(test_features)
    assert np.isfinite(imputed).all()
    assert predictions.shape == (len(test_features),)
    assert np.isfinite(predictions).all()


def test_model_save_and_load(fitted_pipeline, features, tmp_path):
    model_path = tmp_path / "model.pkl"
    save_model(fitted_pipeline, model_path)

    with model_path.open("rb") as file:
        loaded_pipeline = pickle.load(file)

    np.testing.assert_allclose(
        loaded_pipeline.predict(features),
        fitted_pipeline.predict(features),
    )


def test_predict_endpoint(fitted_pipeline, features, tmp_path, monkeypatch):
    model_path = tmp_path / "model.pkl"
    save_model(fitted_pipeline, model_path)
    monkeypatch.setenv("MODEL_PATH", str(model_path))

    row = features.iloc[[0]]
    payload = row.to_dict(orient="records")[0]
    with TestClient(app) as client:
        response = client.post("/predict", json=payload)

    assert response.status_code == 200
    assert response.json()["prediction"] == pytest.approx(fitted_pipeline.predict(row)[0])
