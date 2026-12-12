"""FastAPI service: POST /predict, GET /health, demo page on /."""
import logging
import os
from contextlib import asynccontextmanager

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.data import FEATURES, ROOT
from src.model import MODEL_PATH, build, recommend

VERSION = os.getenv("MODEL_VERSION", "1.0.0")
STATE = {}


class AudioFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    danceability: float = Field(ge=0, le=1)
    energy: float = Field(ge=0, le=1)
    loudness: float = Field(ge=-60, le=5)
    speechiness: float = Field(ge=0, le=1)
    acousticness: float = Field(ge=0, le=1)
    instrumentalness: float = Field(ge=0, le=1)
    liveness: float = Field(ge=0, le=1)
    valence: float = Field(ge=0, le=1)
    tempo: float = Field(gt=0, le=250)


class Query(BaseModel):
    model_config = ConfigDict(extra="forbid")
    track_id: str | None = None
    features: AudioFeatures | None = None
    k: int = Field(10, ge=1, le=50)
    niche_quota: float = Field(0.8, ge=0, le=1)

    @model_validator(mode="after")
    def exactly_one_input(self):
        if (self.track_id is None) == (self.features is None):
            raise ValueError("give exactly one of track_id or features")
        return self


def get_model():
    if "model" not in STATE:
        STATE["model"] = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else build()
    return STATE["model"]


@asynccontextmanager
async def lifespan(_):
    get_model()
    yield


app = FastAPI(title="Music Mood Map", version=VERSION, lifespan=lifespan)


@app.get("/")
def demo():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "model_version": VERSION,
            "n_tracks": len(get_model()["meta"])}


@app.post("/predict")
def predict(query: Query):
    model = get_model()
    exclude = None
    if query.track_id is not None:
        found = np.flatnonzero(model["meta"].track_id.to_numpy() == query.track_id)
        if not len(found):
            raise HTTPException(404, "unknown track_id")
        exclude = int(found[0])
        vector = model["x"][exclude]
    else:
        row = [[getattr(query.features, f) for f in FEATURES]]
        vector = model["scaler"].transform(np.array(row))[0].astype("float32")
    cluster = int(np.argmin(
        np.linalg.norm(model["kmeans"].cluster_centers_ - vector, axis=1)))
    logging.getLogger("uvicorn.error").info(
        "predict cluster=%s version=%s", cluster, VERSION)
    return {"mood": model["moods"][cluster], "model_version": VERSION,
            "similar": recommend(model, vector, query.k, query.niche_quota, exclude)}
