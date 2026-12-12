"""Stage 1: clustering, dimensionality reduction, stability and a null model."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import umap
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, normalized_mutual_info_score,
                             silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from src.data import FEATURES, FIGURES, RESULTS, SEEDS, load_tracks


def sil(x, labels, seed=0):
    return silhouette_score(x, labels, sample_size=5000, random_state=seed)


def kmeans(k, seed=0):
    return KMeans(k, n_init=10, random_state=seed)


def gmm(k, seed=0):
    return GaussianMixture(k, random_state=seed, n_init=2, max_iter=200)


def stability(make, k, x, n=20):
    """ARI between the reference partition and models refit on bootstrap samples."""
    ref = make(k).fit(x).predict(x)
    rng = np.random.default_rng(0)
    scores = [adjusted_rand_score(
        ref, make(k, i).fit(x[rng.integers(0, len(x), len(x))]).predict(x))
        for i in range(n)]
    return float(np.mean(scores)), float(np.std(scores))


def main():
    df = load_tracks()
    x = StandardScaler().fit_transform(df[FEATURES])
    out = {"n_tracks": len(df)}

    # EDA
    df[FEATURES].hist(figsize=(10, 7), bins=40)
    plt.tight_layout()
    plt.savefig(FIGURES / "eda_hist.png", dpi=130)
    plt.close()
    plt.figure(figsize=(6, 5))
    plt.imshow(df[FEATURES].corr(), cmap="coolwarm", vmin=-1, vmax=1)
    plt.xticks(range(9), FEATURES, rotation=60, ha="right")
    plt.yticks(range(9), FEATURES)
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(FIGURES / "eda_corr.png", dpi=130)
    plt.close()

    # Choosing k: four criteria, mean over 5 seeds
    rows = []
    for k in range(2, 11):
        per_seed = []
        for s in SEEDS:
            labels = kmeans(k, s).fit_predict(x)
            per_seed.append([sil(x, labels, s), davies_bouldin_score(x, labels),
                             calinski_harabasz_score(x, labels),
                             gmm(k, s).fit(x).bic(x)])
        m, sd = np.mean(per_seed, 0), np.std(per_seed, 0)
        rows.append(dict(k=k, silhouette=m[0], silhouette_sd=sd[0],
                         davies_bouldin=m[1], calinski_harabasz=m[2], bic=m[3]))
    ks = pd.DataFrame(rows)
    ks.to_csv(RESULTS / "k_selection.csv", index=False)
    fig, axes = plt.subplots(1, 4, figsize=(14, 3))
    for ax, col in zip(axes, ["silhouette", "davies_bouldin",
                              "calinski_harabasz", "bic"]):
        ax.plot(ks.k, ks[col], marker="o")
        ax.set_title(col)
        ax.set_xlabel("k")
    plt.tight_layout()
    plt.savefig(FIGURES / "k_selection.png", dpi=130)
    plt.close()

    # Stability of candidate k
    out["stability"] = {
        name: {k: stability(make, k, x) for k in (2, 3, 4, 5, 6)}
        for name, make in (("kmeans", kmeans), ("gmm", gmm))}
    k = 4  # compromise between criteria, stability and playlist usefulness
    out["k"] = k
    km = kmeans(k).fit(x)
    labels = km.labels_
    g_labels = gmm(k).fit(x).predict(x)
    out["kmeans_vs_gmm_ari"] = adjusted_rand_score(labels, g_labels)
    for name, lab in (("kmeans", labels), ("gmm", g_labels)):
        out[name] = {
            "silhouette": sil(x, lab),
            "ari_genre": adjusted_rand_score(df.playlist_genre, lab),
            "nmi_genre": normalized_mutual_info_score(df.playlist_genre, lab)}

    # DBSCAN as a third method: shows that there are no density gaps
    dist = NearestNeighbors(n_neighbors=10).fit(x).kneighbors(x)[0][:, -1]
    out["dbscan"] = []
    for q in (0.5, 0.75, 0.9, 0.95):
        eps = float(np.quantile(dist, q))
        lab = DBSCAN(eps=eps, min_samples=10).fit_predict(x)
        sizes = np.bincount(lab[lab >= 0])
        out["dbscan"].append(dict(
            eps=eps, n_clusters=len(sizes), noise=float((lab < 0).mean()),
            largest_share=float(sizes.max() / len(x))))

    # Profiles
    z = pd.DataFrame(x, columns=FEATURES).groupby(labels).mean()
    z["share"] = np.bincount(labels) / len(df)
    z.to_csv(RESULTS / "cluster_profiles_z.csv")
    raw = df.groupby(labels)[FEATURES + ["track_popularity"]].mean()
    raw.to_csv(RESULTS / "cluster_profiles_raw.csv")
    pd.crosstab(labels, df.playlist_genre, normalize="index").to_csv(
        RESULTS / "cluster_genre.csv")

    # Null models: same pipeline on data with no cluster structure
    out["null"] = {}
    for name in ("real", "shuffled_columns", "gaussian_same_cov"):
        scores, aris = [], []
        for s in SEEDS:
            rng = np.random.default_rng(s)
            if name == "real":
                data = x
            elif name == "shuffled_columns":
                data = np.column_stack([rng.permutation(c) for c in x.T])
            else:
                data = rng.multivariate_normal(np.zeros(9), np.cov(x.T), len(x))
            lab = kmeans(k, s).fit_predict(data)
            scores.append(sil(data, lab, s))
            half = rng.choice(len(data), len(data) // 2, replace=False)
            aris.append(adjusted_rand_score(
                lab, kmeans(k, s + 100).fit(data[half]).predict(data)))
        out["null"][name] = dict(
            silhouette=float(np.mean(scores)), silhouette_sd=float(np.std(scores)),
            half_sample_ari=float(np.mean(aris)),
            half_sample_ari_sd=float(np.std(aris)))

    # Three 2-D maps on the same 5000 tracks
    idx = np.random.default_rng(0).choice(len(x), 5000, replace=False)
    pca = PCA(2).fit(x)
    out["pca_explained_2d"] = float(pca.explained_variance_ratio_.sum())
    maps = {"PCA": pca.transform(x[idx]),
            "t-SNE": TSNE(perplexity=30, random_state=0).fit_transform(x[idx]),
            "UMAP": umap.UMAP(random_state=0).fit_transform(x[idx])}
    genre_codes = df.playlist_genre.astype("category").cat.codes.values
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for j, (name, pts) in enumerate(maps.items()):
        for i, (title, c) in enumerate((("cluster", labels),
                                        ("genre", genre_codes))):
            axes[i, j].scatter(*pts.T, c=c[idx], s=2, cmap="tab10", vmin=0, vmax=9)
            axes[i, j].set_title(f"{name}, colour = {title}")
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
    plt.tight_layout()
    plt.savefig(FIGURES / "embeddings.png", dpi=130)
    plt.close()

    (RESULTS / "stage1.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out, indent=1, default=float))
    print(ks.round(3).to_string())
    print(z.round(2).to_string())


if __name__ == "__main__":
    main()
