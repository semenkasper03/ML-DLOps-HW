import pickle

import numpy as np

from utils import FEATURES


def test_pipeline_handles_missing_values_and_unknown_categories(raw_data, trained_pipeline):
    sample = raw_data.loc[:2, FEATURES].copy()
    sample.loc[0, "neighbourhood_cleansed"] = "Unseen district"
    sample.loc[1, "bathrooms"] = np.nan
    sample.loc[2, "beds"] = np.nan

    transformed = trained_pipeline.named_steps["preprocessor"].transform(sample)
    predictions = trained_pipeline.predict(sample)

    assert transformed.shape[0] == len(sample)
    assert np.isfinite(transformed).all()
    assert predictions.shape == (len(sample),)
    assert np.isfinite(predictions).all()
    assert (predictions > 0).all()


def test_pickle_roundtrip_preserves_predictions(raw_data, trained_pipeline, model_path):
    sample = raw_data[FEATURES]
    expected = trained_pipeline.predict(sample)
    with model_path.open("rb") as stream:
        loaded = pickle.load(stream)

    np.testing.assert_allclose(
        loaded.predict(sample), expected, rtol=1e-12, atol=1e-10
    )
