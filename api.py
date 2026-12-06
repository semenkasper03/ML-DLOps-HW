import os
import pickle
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field

from utils import FEATURES, NUMERIC_FEATURES


class Listing(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    accommodates: int = Field(ge=1, strict=True)
    bathrooms: float | None = Field(ge=0)
    bedrooms: float | None = Field(ge=0)
    beds: float | None = Field(ge=0)
    minimum_nights: float | None = Field(ge=1)
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


class PredictionRequest(BaseModel):
    instances: list[Listing] = Field(min_length=1)


@asynccontextmanager
async def lifespan(app):
    path = os.getenv("MODEL_PATH", "models/model.pkl")
    with open(path, "rb") as f:
        app.state.model = pickle.load(f)
    yield


app = FastAPI(lifespan=lifespan)


@app.post("/predict")
def predict(data: PredictionRequest, request: Request):
    X = pd.DataFrame([row.model_dump() for row in data.instances], columns=FEATURES)
    X[NUMERIC_FEATURES] = X[NUMERIC_FEATURES].apply(pd.to_numeric)
    return {"predictions": request.app.state.model.predict(X).tolist()}
