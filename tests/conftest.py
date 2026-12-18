import pickle

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api import app
from utils import build_pipeline, prepare_data


@pytest.fixture
def raw_data():
    rows = []
    for i in range(16):
        rows.append({
            "listing_id": 1000 + i // 2,
            "snapshot_date": "2026-03-21" if i % 2 == 0 else "2026-06-15",
            "latitude": 51.5 + i * 0.001,
            "longitude": -0.1 + i * 0.001,
            "accommodates": 1 + i % 4,
            "bathrooms": np.nan if i == 3 else float(1 + i % 2),
            "bedrooms": float(1 + i % 3),
            "beds": float(1 + i % 4),
            "minimum_nights": float(1 + i % 3),
            "neighbourhood_cleansed": "Camden" if i % 2 else "Westminster",
            "property_type": "Apartment" if i % 3 else "House",
            "room_type": "Entire home/apt" if i % 2 else "Private room",
            "price": float(80 + 10 * (i // 2) + 4 * (i % 2)),
        })
    return pd.DataFrame(rows)


@pytest.fixture
def trained_pipeline(raw_data):
    X, y, _ = prepare_data(raw_data)
    pipeline = build_pipeline(n_estimators=5)
    pipeline.fit(X, y)
    return pipeline


@pytest.fixture
def model_path(tmp_path, trained_pipeline):
    path = tmp_path / "model.pkl"
    with path.open("wb") as stream:
        pickle.dump(trained_pipeline, stream)
    return path


@pytest.fixture
def api_client(monkeypatch, model_path):
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    with TestClient(app) as client:
        yield client
