import os
import pickle
from pathlib import Path

from utils import read_csv_from_s3, prepare_data, split_data, build_pipeline, evaluate


def main():
    df = read_csv_from_s3()
    X, y, groups = prepare_data(df)
    X_train, X_test, y_train, y_test = split_data(X, y, groups)

    model = build_pipeline()
    model.fit(X_train, y_train)
    print(evaluate(y_test, model.predict(X_test)))

    path = Path(os.getenv("MODEL_PATH", "models/model.pkl"))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(model, f)
    print(f"Модель сохранена: {path}")


if __name__ == "__main__":
    main()
