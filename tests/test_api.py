import numpy as np
import pandas as pd
import pytest

from utils import FEATURES


def test_predict_matches_saved_pipeline(api_client, raw_data, trained_pipeline):
    instances = raw_data.loc[:1, FEATURES].to_dict(orient="records")
    instances[0]["bathrooms"] = None
    instances[1]["neighbourhood_cleansed"] = "Unseen district"

    response = api_client.post("/predict", json={"instances": instances})

    assert response.status_code == 200
    predictions = response.json()["predictions"]
    assert len(predictions) == len(instances)
    assert np.isfinite(predictions).all()
    expected = trained_pipeline.predict(pd.DataFrame(instances, columns=FEATURES))
    np.testing.assert_allclose(predictions, expected, rtol=1e-12, atol=1e-10)


@pytest.mark.parametrize("invalid_kind", ["missing_field", "invalid_latitude", "empty_batch"])
def test_predict_rejects_invalid_payload(api_client, raw_data, invalid_kind):
    instance = raw_data.loc[0, FEATURES].to_dict()
    if invalid_kind == "missing_field":
        instance.pop("room_type")
    elif invalid_kind == "invalid_latitude":
        instance["latitude"] = 91
    payload = {"instances": [] if invalid_kind == "empty_batch" else [instance]}

    response = api_client.post("/predict", json=payload)

    assert response.status_code == 422
