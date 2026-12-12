"""Loading and cleaning of the Spotify audio-features dataset."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "spotify_songs.csv"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
SEEDS = [0, 1, 2, 3, 4]
FEATURES = ["danceability", "energy", "loudness", "speechiness", "acousticness",
            "instrumentalness", "liveness", "valence", "tempo"]


def load_tracks(path=DATA):
    """One row per track_id, with popularity tier and a latin-playlist flag."""
    raw = pd.read_csv(path).dropna(subset=["track_name", "track_artist"])
    latin_ids = set(raw.loc[raw.playlist_genre == "latin", "track_id"])
    df = raw.drop_duplicates("track_id").reset_index(drop=True)
    df["latin"] = df.track_id.isin(latin_ids)
    df["year"] = df.track_album_release_date.str[:4].astype(int)
    # "niche" = artist outside the top 20 % by mean track popularity
    artist_pop = df.groupby("track_artist").track_popularity.transform("mean")
    df["niche"] = artist_pop < artist_pop.quantile(0.8)
    return df
