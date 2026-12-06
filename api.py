import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, FiniteFloat


class ListingFeatures(BaseModel):
    latitude: FiniteFloat
    longitude: FiniteFloat
    accommodates: int
    bathrooms: FiniteFloat | None = None
    bedrooms: FiniteFloat | None = None
    beds: FiniteFloat | None = None
    minimum_nights: FiniteFloat | None = None
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = Path(os.getenv("MODEL_PATH", "model.pkl"))
    with model_path.open("rb") as file:
        app.state.pipeline = pickle.load(file)
    yield


app = FastAPI(title="Listings Price API", lifespan=lifespan)


@app.post("/predict")
def predict(features: ListingFeatures, request: Request) -> dict[str, float]:
    frame = pd.DataFrame([features.model_dump()])
    prediction = request.app.state.pipeline.predict(frame)[0]
    return {"prediction": float(prediction)}
