from io import BytesIO
from unittest.mock import Mock

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal, assert_series_equal

import utils


def test_read_csv_from_s3_uses_mock_client(monkeypatch):
    body = BytesIO(b"listing_id,price\n1,100.0\n2,150.0\n")
    client = Mock()
    client.get_object.return_value = {"Body": body}
    factory = Mock(return_value=client)
    monkeypatch.setattr(utils, "load_dotenv", lambda: None)
    monkeypatch.setattr(utils.boto3, "client", factory)
    monkeypatch.setenv("S3_ENDPOINT_URL", "https://s3.example.test")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "test-region")

    actual = utils.read_csv_from_s3("test-bucket", "prepared/test.csv")

    expected = pd.DataFrame({"listing_id": [1, 2], "price": [100.0, 150.0]})
    assert_frame_equal(actual, expected)
    factory.assert_called_once_with(
        "s3", endpoint_url="https://s3.example.test", region_name="test-region"
    )
    client.get_object.assert_called_once_with(
        Bucket="test-bucket", Key="prepared/test.csv"
    )
    assert body.closed


def test_prepare_data_cleans_rows_without_mutating_input(raw_data):
    invalid = raw_data.iloc[:3].copy()
    invalid["listing_id"] = [2001, 2002, 2003]
    invalid["price"] = [0, -5, "not-a-price"]
    data = pd.concat([raw_data, raw_data.iloc[[0]], invalid], ignore_index=True)
    original = data.copy(deep=True)

    X, y, groups = utils.prepare_data(data)
    X_again, y_again, groups_again = utils.prepare_data(data)

    assert len(X) == len(raw_data)
    assert list(X.columns) == utils.FEATURES
    assert y.gt(0).all()
    assert np.isfinite(y).all()
    assert X["bathrooms"].isna().sum() == 1
    assert groups.nunique() == 8
    assert_frame_equal(data, original)
    assert_frame_equal(X, X_again)
    assert_series_equal(y, y_again)
    assert_series_equal(groups, groups_again)


def test_split_keeps_listing_ids_in_one_partition(raw_data):
    X, y, groups = utils.prepare_data(raw_data)
    X_train, X_test, y_train, y_test = utils.split_data(X, y, groups)

    train_ids = set(groups.loc[X_train.index])
    test_ids = set(groups.loc[X_test.index])
    assert train_ids.isdisjoint(test_ids)
    assert train_ids | test_ids == set(groups)
    assert len(X_train) + len(X_test) == len(X)
    assert X_train.index.equals(y_train.index)
    assert X_test.index.equals(y_test.index)
