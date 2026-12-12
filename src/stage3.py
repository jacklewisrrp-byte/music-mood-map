"""Stage 3: does the find-similar recommender treat niche artists differently?"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import normalized_mutual_info_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from src.data import FEATURES, FIGURES, RESULTS, SEEDS, load_tracks

K, POOL, BOOST, N_BOOT = 10, 200, 1.0, 1000


def rerank(dist, cand, popularity, boost=0.0, min_niche=0, niche=None):
    """Top-K of each candidate pool by -distance + boost * popularity/100."""
    score = -dist + boost * popularity[cand] / 100
    order = np.take_along_axis(cand, np.argsort(-score, axis=1), axis=1)
    if min_niche == 0:
        return order[:, :K]
    out = np.empty((len(order), K), dtype=int)
    for r, row in enumerate(order):
        is_niche = niche[row]
        forced = row[is_niche][:min_niche]
        rest = row[~np.isin(row, forced)][:K - len(forced)]
        out[r] = np.r_[forced, rest]
    return out


def ci(stat, n, seed=0):
    rng = np.random.default_rng(seed)
    vals = [stat(rng.integers(0, n, n)) for _ in range(N_BOOT)]
    return [float(stat(np.arange(n))), *map(float, np.percentile(vals, [2.5, 97.5]))]


def metrics(recs, queries, niche, genre, latin, n_items):
    slots_niche = niche[recs].mean(1)
    prec = (genre[recs] == genre[queries][:, None]).mean(1)
    seen = np.zeros(n_items, bool)
    seen[recs.ravel()] = True

    def coverage_ratio(i):
        s, g = seen[i], niche[i]
        return s[g].mean() / s[~g].mean()

    def gap(mask):
        def f(i):
            m = mask[queries][i]
            return prec[i][m].mean() - prec[i][~m].mean()
        return f

    both = niche & latin
    return {
        "exposure_ratio": ci(lambda i: slots_niche[i].mean() / niche.mean(),
                             len(queries)),
        "coverage_parity_ratio": ci(coverage_ratio, n_items),
        "genre_precision": ci(lambda i: prec[i].mean(), len(queries)),
        "quality_gap_niche": ci(gap(niche), len(queries)),
        "quality_gap_latin": ci(gap(latin), len(queries)),
        "quality_gap_niche_latin": ci(gap(both), len(queries)),
        "coverage_ratio_niche_latin": ci(
            lambda i: seen[i][both[i]].mean() / seen[i].mean(), n_items),
    }


def main():
    df = load_tracks()
    x = StandardScaler().fit_transform(df[FEATURES])
    niche, latin = df.niche.values, df.latin.values
    genre = df.playlist_genre.to_numpy(dtype=str)
    pop = df.track_popularity.values.astype(float)
    out = {"niche_share": float(niche.mean()), "latin_share": float(latin.mean()),
           "niche_latin_share": float((niche & latin).mean())}

    # Do clusters follow popularity, language or sound?
    cluster = KMeans(4, n_init=10, random_state=0).fit_predict(x)
    pop_q = pd.qcut(df.track_popularity.rank(method="first"), 4, labels=False)
    decade = (df.year // 10).values
    out["cluster_nmi"] = {
        "genre": normalized_mutual_info_score(cluster, genre),
        "popularity_quartile": normalized_mutual_info_score(cluster, pop_q),
        "niche_flag": normalized_mutual_info_score(cluster, niche),
        "latin_flag": normalized_mutual_info_score(cluster, latin),
        "decade": normalized_mutual_info_score(cluster, decade)}
    out["mean_popularity_by_cluster"] = df.groupby(cluster).track_popularity.mean().tolist()

    # Proxy features: can sound alone predict the group?
    out["proxy"] = {}
    for name, target in (("niche", niche), ("latin", latin)):
        aucs, imps = [], []
        for s in SEEDS:
            a, b, ya, yb = train_test_split(x, target, test_size=0.3,
                                            stratify=target, random_state=s)
            rf = RandomForestClassifier(100, min_samples_leaf=10, random_state=s,
                                        n_jobs=-1).fit(a, ya)
            aucs.append(roc_auc_score(yb, rf.predict_proba(b)[:, 1]))
            sub = np.random.default_rng(s).choice(len(b), 2000, replace=False)
            imps.append(permutation_importance(
                rf, b[sub], yb[sub], scoring="roc_auc", n_repeats=3,
                random_state=s).importances_mean)
        imp = np.mean(imps, 0)
        out["proxy"][name] = {
            "auc": [float(np.mean(aucs)), float(np.std(aucs))],
            "top_features": [[FEATURES[i], float(imp[i])]
                             for i in np.argsort(-imp)[:3]]}

    # Recommender audit on 4000 random query tracks
    queries = np.random.default_rng(0).choice(len(df), 4000, replace=False)
    dist, cand = NearestNeighbors(n_neighbors=POOL + 1).fit(x).kneighbors(x[queries])
    dist, cand = dist[:, 1:], cand[:, 1:]

    def run(**kw):
        return metrics(rerank(dist, cand, pop, niche=niche, **kw),
                       queries, niche, genre, latin, len(df))

    out["sound_only"] = run()
    out["popularity_boosted"] = run(boost=BOOST)
    out["mitigated_quota5"] = run(boost=BOOST, min_niche=5)

    curve = []
    for q in range(11):
        recs = rerank(dist, cand, pop, boost=BOOST, min_niche=q, niche=niche)
        curve.append(dict(
            min_niche=q,
            exposure_ratio=niche[recs].mean() / niche.mean(),
            genre_precision=(genre[recs] == genre[queries][:, None]).mean(),
            mean_popularity=pop[recs].mean()))
    curve = pd.DataFrame(curve)
    curve.to_csv(RESULTS / "tradeoff.csv", index=False)

    boosts = []
    for b in (0, 0.25, 0.5, 1, 2, 4):
        recs = rerank(dist, cand, pop, boost=b)
        boosts.append(dict(boost=b,
                           exposure_ratio=niche[recs].mean() / niche.mean(),
                           genre_precision=(genre[recs] == genre[queries][:, None]).mean(),
                           mean_popularity=pop[recs].mean()))
    boosts = pd.DataFrame(boosts)
    boosts.to_csv(RESULTS / "boost_sweep.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, frame, col, title in (
            (axes[0], boosts, "boost", "popularity boost (the problem)"),
            (axes[1], curve, "min_niche", "niche quota out of 10 (the mitigation)")):
        ax.plot(frame.exposure_ratio, frame.genre_precision, marker="o")
        for _, r in frame.iterrows():
            ax.annotate(f"{r[col]:g}", (r.exposure_ratio, r.genre_precision), fontsize=8)
        ax.axvline(1, ls="--", c="grey")
        ax.set_xlabel("niche exposure ratio (1 = parity)")
        ax.set_ylabel("genre precision@10")
        ax.set_title(title, fontsize=10)
    plt.tight_layout()
    plt.savefig(FIGURES / "tradeoff.png", dpi=130)
    plt.close()

    (RESULTS / "stage3.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))
    print(curve.round(3).to_string())
    print(boosts.round(3).to_string())


if __name__ == "__main__":
    main()
