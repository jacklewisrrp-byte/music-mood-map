"""Find-similar-tracks model: standardised audio features + k-means moods."""
import joblib
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from src.data import FEATURES, ROOT, load_tracks

MODEL_PATH = ROOT / "models" / "model.joblib"
POOL = 200


def mood_names(centers):
    """Name the four k-means centres from their most distinctive feature."""
    col = {f: i for i, f in enumerate(FEATURES)}
    names = [None] * len(centers)
    left = set(range(len(centers)))
    for name, score in (
            ("instrumental", lambda c: c[col["instrumentalness"]]),
            ("calm acoustic", lambda c: c[col["acousticness"]] - c[col["energy"]]),
            ("upbeat happy", lambda c: c[col["valence"]] + c[col["danceability"]])):
        best = max(left, key=lambda i: score(centers[i]))
        names[best] = name
        left.remove(best)
    names[left.pop()] = "intense dark"
    return names


def build(df=None):
    df = load_tracks() if df is None else df
    scaler = StandardScaler().fit(df[FEATURES].to_numpy())
    x = scaler.transform(df[FEATURES].to_numpy())
    km = KMeans(4, n_init=10, random_state=0).fit(x)
    meta = df[["track_id", "track_name", "track_artist", "playlist_genre",
               "track_popularity", "niche"]].reset_index(drop=True)
    return {"scaler": scaler, "kmeans": km, "x": x.astype("float32"),
            "meta": meta, "moods": mood_names(km.cluster_centers_)}


def recommend(model, vector, k=10, niche_quota=0.8, exclude=None):
    """Nearest tracks by sound, with at least niche_quota of them from niche artists."""
    meta, x = model["meta"], model["x"]
    dist = np.linalg.norm(x - vector, axis=1)
    if exclude is not None:
        dist[exclude] = np.inf
    pool = np.argsort(dist, kind="stable")[:max(POOL, 5 * k)]
    need = int(round(niche_quota * k))
    is_niche = meta.niche.to_numpy()[pool]
    forced = pool[is_niche][:need]
    rest = pool[~np.isin(pool, forced)][:k - len(forced)]
    chosen = np.r_[forced, rest]
    chosen = chosen[np.argsort(dist[chosen], kind="stable")]
    return [dict(meta.iloc[i][["track_id", "track_name", "track_artist",
                               "playlist_genre"]],
                 popularity=int(meta.track_popularity.iloc[i]),
                 niche_artist=bool(meta.niche.iloc[i]),
                 distance=round(float(dist[i]), 3)) for i in chosen]


if __name__ == "__main__":
    MODEL_PATH.parent.mkdir(exist_ok=True)
    model = build()
    joblib.dump(model, MODEL_PATH, compress=3)
    print("saved", MODEL_PATH, "tracks:", len(model["meta"]), "moods:", model["moods"])
