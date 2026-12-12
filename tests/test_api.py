import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api import app
from src.data import load_tracks
from src.drift import psi

FEATS = dict(danceability=0.7, energy=0.8, loudness=-5, speechiness=0.05,
             acousticness=0.1, instrumentalness=0.0, liveness=0.1,
             valence=0.8, tempo=120)


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["n_tracks"] > 28000


def test_predict_from_features(client):
    r = client.post("/predict", json={"features": FEATS, "k": 5})
    assert r.status_code == 200 and len(r.json()["similar"]) == 5
    assert r.json()["mood"] == "upbeat happy"


def test_predict_excludes_query_track(client):
    track_id = load_tracks().track_id.iloc[0]
    similar = client.post("/predict", json={"track_id": track_id}).json()["similar"]
    assert track_id not in [t["track_id"] for t in similar]


def test_niche_quota_is_respected(client):
    similar = client.post("/predict", json={"features": FEATS, "k": 10,
                                            "niche_quota": 0.8}).json()["similar"]
    assert sum(t["niche_artist"] for t in similar) >= 8


@pytest.mark.parametrize("payload", [
    {},
    {"features": {**FEATS, "energy": 2}},
    {"features": FEATS, "k": 0},
    {"features": FEATS, "track_id": "x"},
])
def test_invalid_input_is_rejected(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_unknown_track(client):
    assert client.post("/predict", json={"track_id": "nope"}).status_code == 404


def test_psi_detects_shift():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=5000), rng.normal(size=5000)
    assert psi(a, b) < 0.02
    assert psi(a, b + 1) > 0.25
