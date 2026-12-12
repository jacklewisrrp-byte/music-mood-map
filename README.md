# The Music Mood Map

ML II Final Research Project (RK2), variant 9: mood clusters, generative models and a
popularity-bias audit on 28,352 Spotify tracks.

**Thesis tested:** "clusters follow popularity, not sound". Result: mostly rejected.
Clusters follow sound; popularity bias enters when popularity is added to the ranking.

## Layout

| Path | Content |
|---|---|
| `notebooks/music_mood_map.ipynb` | runs all experiments |
| `src/stage1.py`, `stage2.py`, `stage3.py`, `drift.py` | experiments |
| `src/model.py`, `src/api.py` | model and FastAPI service |
| `results/`, `figures/` | every number and figure used in the report |
| `reports/` | report, Model Card, demo video |
| `tests/`, `.github/workflows/ci.yml`, `Dockerfile` | MLOps |

## Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
jupyter nbconvert --to notebook --execute --inplace notebooks/music_mood_map.ipynb
python -m src.track          # log results to MLflow (mlflow.db)
python -m src.model          # build models/model.joblib
uvicorn src.api:app --port 8000     # http://localhost:8000 and /docs
pytest -q && flake8 src tests
python scripts/make_report.py
```

Seeds are fixed (0-4 for repeated runs). Small numeric differences can appear on other
hardware or library versions.

## API

```bash
curl localhost:8000/health
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' -d \
 '{"features":{"danceability":0.7,"energy":0.8,"loudness":-5,"speechiness":0.05,
   "acousticness":0.1,"instrumentalness":0,"liveness":0.1,"valence":0.8,"tempo":120},
   "k":5,"niche_quota":0.8}'
```

`/predict` accepts either `features` or a `track_id` from the dataset.

## Docker

```bash
docker build --build-arg MODEL_VERSION=1.0.0 -t music-mood-map:1.0.0 .
docker run -d --name mood -p 8000:8000 music-mood-map:1.0.0
```

## Rollback plan

1. Every release is an immutable image tag (`music-mood-map:X.Y.Z`); keep the last two.
2. Roll back if `/health` fails, error rate rises, tests on live data fail, or the niche
   exposure ratio drops below 0.9 after a model change.
3. `docker rm -f mood && docker run -d --name mood -p 8000:8000 music-mood-map:<previous>`
4. Check `/health` reports the previous `model_version`, then investigate offline.
5. A drift alert alone is not a reason to roll back: first check the incoming data, then
   retrain and compare on the same audit before releasing.

## Data

Spotify songs, TidyTuesday 2020-01-21 (collected with `spotifyr`):
https://github.com/rfordatascience/tidytuesday/tree/master/data/2020/2020-01-21

## AI use

Code, figures and report text were generated with an AI assistant (Claude).
