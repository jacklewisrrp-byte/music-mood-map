"""Stage 2: conditional VAE and conditional WGAN-GP on audio feature vectors.

Both models are conditioned on the playlist genre, so that the synthetic rows
carry a label and "train on synthetic, test on real" is possible.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import jensenshannon
from scipy.stats import wasserstein_distance
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import QuantileTransformer
from torch import nn

from src.data import FEATURES, FIGURES, RESULTS, SEEDS, load_tracks

D, G, Z = len(FEATURES), 6, 4
BETAS = [0.1, 0.5, 1.0, 2.0, 4.0]


def mlp(n_in, n_out, h=128):
    return nn.Sequential(nn.Linear(n_in, h), nn.LeakyReLU(0.2),
                         nn.Linear(h, h), nn.LeakyReLU(0.2), nn.Linear(h, n_out))


def train_vae(x, c, beta, seed, epochs=30):
    torch.manual_seed(seed)
    enc, dec = mlp(D + G, 2 * Z), mlp(Z + G, D)
    opt = torch.optim.Adam([*enc.parameters(), *dec.parameters()], lr=2e-3)
    for _ in range(epochs):
        for i in torch.randperm(len(x)).split(256):
            mu, logvar = enc(torch.cat([x[i], c[i]], 1)).chunk(2, 1)
            z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
            rec = dec(torch.cat([z, c[i]], 1))
            # Gaussian likelihood with sigma^2 = 0.1
            recon = ((rec - x[i]) ** 2).sum(1).mean() / (2 * 0.1)
            kl = -0.5 * (1 + logvar - mu ** 2 - logvar.exp()).sum(1).mean()
            opt.zero_grad()
            (recon + beta * kl).backward()
            opt.step()
    return enc, dec


def train_gan(x, c, seed, steps=2500, n_critic=5, gp=10.0):
    torch.manual_seed(seed)
    gen, critic = mlp(16 + G, D), mlp(D + G, 1)
    og = torch.optim.Adam(gen.parameters(), lr=5e-4, betas=(0.5, 0.9))
    oc = torch.optim.Adam(critic.parameters(), lr=5e-4, betas=(0.5, 0.9))
    for _ in range(steps):
        for _ in range(n_critic):
            i = torch.randint(len(x), (128,))
            fake = gen(torch.cat([torch.randn(128, 16), c[i]], 1)).detach()
            a = torch.rand(128, 1)
            mix = (a * x[i] + (1 - a) * fake).requires_grad_(True)
            grad = torch.autograd.grad(
                critic(torch.cat([mix, c[i]], 1)).sum(), mix, create_graph=True)[0]
            loss = (critic(torch.cat([fake, c[i]], 1)).mean()
                    - critic(torch.cat([x[i], c[i]], 1)).mean()
                    + gp * ((grad.norm(2, 1) - 1) ** 2).mean())
            oc.zero_grad()
            loss.backward()
            oc.step()
        i = torch.randint(len(x), (128,))
        fake = gen(torch.cat([torch.randn(128, 16), c[i]], 1))
        og.zero_grad()
        (-critic(torch.cat([fake, c[i]], 1)).mean()).backward()
        og.step()
    return gen


@torch.no_grad()
def sample(net, n_z, c, seed):
    g = torch.Generator().manual_seed(seed)
    return net(torch.cat([torch.randn(len(c), n_z, generator=g), c], 1)).numpy()


def rf_accuracy(x_train, y_train, x_test, y_test, seed):
    rf = RandomForestClassifier(100, min_samples_leaf=5, random_state=seed, n_jobs=-1)
    return accuracy_score(y_test, rf.fit(x_train, y_train).predict(x_test))


class Evaluator:
    def __init__(self, x_train, y_train, x_test, y_test):
        self.xtr, self.ytr, self.xte, self.yte = x_train, y_train, x_test, y_test
        self.modes = KMeans(30, n_init=4, random_state=0).fit(x_train)
        self.real_share = np.bincount(self.modes.labels_, minlength=30) / len(x_train)
        self.nn = NearestNeighbors(n_neighbors=1).fit(x_train)
        self.d_test = self.nn.kneighbors(x_test)[0][:, 0]

    def __call__(self, syn, y_syn, seed):
        """syn has as many rows as the training set, with the same genre labels."""
        rng = np.random.default_rng(seed)
        n = len(self.xte)
        s = syn[rng.choice(len(syn), n, replace=False)]
        both = np.vstack([self.xte, s])
        y = np.r_[np.zeros(n), np.ones(n)]
        a, b, ya, yb = train_test_split(both, y, test_size=0.5, stratify=y,
                                        random_state=seed)
        rf = RandomForestClassifier(100, min_samples_leaf=5, random_state=seed,
                                    n_jobs=-1).fit(a, ya)
        share = np.bincount(self.modes.predict(syn), minlength=30) / len(syn)
        d_syn = self.nn.kneighbors(s)[0][:, 0]
        return {
            "c2st_auc": roc_auc_score(yb, rf.predict_proba(b)[:, 1]),
            "wasserstein": np.mean([wasserstein_distance(self.xte[:, j], syn[:, j])
                                    for j in range(D)]),
            "modes_missing": int((share < 0.2 * self.real_share).sum()),
            "mode_js": jensenshannon(self.real_share, share, base=2),
            "tstr_acc": rf_accuracy(syn, y_syn, self.xte, self.yte, seed),
            "dcr_median_syn": np.median(d_syn),
            "dcr_median_holdout": np.median(self.d_test),
            # share of synthetic rows closer to train than 5 % of real holdout rows
            "too_close_share": np.mean(d_syn < np.quantile(self.d_test, 0.05)),
        }


def summarise(rows):
    f = pd.DataFrame(rows)
    return {c: [float(f[c].mean()), float(f[c].std())] for c in f}


def main():
    torch.set_num_threads(2)
    df = load_tracks()
    genres = sorted(df.playlist_genre.unique())
    y = df.playlist_genre.map({g: i for i, g in enumerate(genres)}).to_numpy()
    itr, ite = train_test_split(np.arange(len(df)), test_size=0.2,
                                stratify=y, random_state=0)
    qt = QuantileTransformer(output_distribution="normal", random_state=0)
    xtr = qt.fit_transform(df[FEATURES].values[itr]).astype("float32").clip(-4, 4)
    xte = qt.transform(df[FEATURES].values[ite]).astype("float32").clip(-4, 4)
    tx = torch.tensor(xtr)
    tc = torch.eye(G)[y[itr]]
    ev = Evaluator(xtr, y[itr], xte, y[ite])

    out = {"genres": genres, "n_train": len(itr), "n_test": len(ite)}
    out["trtr_acc"] = summarise([{"acc": rf_accuracy(xtr, y[itr], xte, y[ite], s)}
                                 for s in SEEDS])["acc"]
    out["majority_acc"] = float(np.bincount(y[ite]).max() / len(ite))

    out["beta_sweep"] = {}
    for beta in BETAS:
        rows = []
        for s in SEEDS:
            enc, dec = train_vae(tx, tc, beta, s)
            with torch.no_grad():
                t = torch.tensor(xte)
                mu, logvar = enc(torch.cat([t, torch.eye(G)[y[ite]]], 1)).chunk(2, 1)
                mse = ((dec(torch.cat([mu, torch.eye(G)[y[ite]]], 1)) - t) ** 2).mean()
                kl_dim = (-0.5 * (1 + logvar - mu ** 2 - logvar.exp())).mean(0)
            r = ev(sample(dec, Z, tc, s), y[itr], s)
            r.update(recon_mse=float(mse), kl=float(kl_dim.sum()),
                     active_dims=int((kl_dim > 0.1).sum()))
            rows.append(r)
            if beta == 0.5 and s == 0:
                keep = enc, dec
        out["beta_sweep"][str(beta)] = summarise(rows)
        print("beta", beta, {k: round(v[0], 3)
                             for k, v in out["beta_sweep"][str(beta)].items()}, flush=True)

    rows = []
    for s in SEEDS:
        gen = train_gan(tx, tc, s)
        syn = sample(gen, 16, tc, s)
        rows.append(ev(syn, y[itr], s))
        print("gan seed", s, {k: round(float(v), 3) for k, v in rows[-1].items()}, flush=True)
        if s == 0:
            gan_syn = syn
    out["gan"] = summarise(rows)

    # Latent space and interpolation (beta = 0.5, seed 0)
    enc, dec = keep
    with torch.no_grad():
        mu = enc(torch.cat([tx, tc], 1)).chunk(2, 1)[0].numpy()
    pca = PCA(2).fit(mu)
    pts = pca.transform(mu)
    cluster = KMeans(4, n_init=10, random_state=0).fit_predict(xtr)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, c, title in ((axes[0], y[itr], "genre"), (axes[1], cluster, "mood cluster")):
        ax.scatter(*pts[::4].T, c=c[::4], s=2, cmap="tab10", vmin=0, vmax=9)
        ax.set_title(f"CVAE latent space (PCA of 4-D), colour = {title}")
    plt.tight_layout()
    plt.savefig(FIGURES / "latent.png", dpi=130)
    plt.close()

    nn_all = NearestNeighbors(n_neighbors=1).fit(xtr)
    names = df[["track_name", "track_artist", "playlist_genre"]].values[itr]
    # walk from the average calm track to the average high-energy track
    energy = xtr[:, FEATURES.index("energy")]
    a = mu[energy < np.quantile(energy, 0.1)].mean(0)
    b = mu[energy > np.quantile(energy, 0.9)].mean(0)
    pop = torch.eye(G)[[genres.index("pop")]]
    path = []
    with torch.no_grad():
        for t in np.linspace(0, 1, 7):
            z = torch.tensor((1 - t) * a + t * b, dtype=torch.float32)[None]
            v = dec(torch.cat([z, pop], 1)).numpy()
            i = nn_all.kneighbors(v)[1][0, 0]
            feats = qt.inverse_transform(v)[0]
            path.append([round(float(t), 2), *map(str, names[i]),
                         round(float(feats[1]), 2), round(float(feats[4]), 2)])
    pd.DataFrame(path, columns=["t", "nearest_track", "artist", "genre", "energy",
                                "acousticness"]).to_csv(
        RESULTS / "interpolation.csv", index=False)

    dist, idx = nn_all.kneighbors(gan_syn[:8])
    pd.DataFrame(
        [[genres[y[itr][r]], *map(str, names[i[0]]), round(float(d[0]), 2)]
         for r, (d, i) in enumerate(zip(dist, idx))],
        columns=["asked_genre", "nearest_track", "artist", "its_genre", "distance"]
    ).to_csv(RESULTS / "gan_nearest.csv", index=False)

    fig, axes = plt.subplots(3, 3, figsize=(10, 8))
    vsyn = sample(keep[1], Z, tc, 0)
    for j, ax in enumerate(axes.flat):
        for data, label in ((xtr, "real"), (vsyn, "VAE"), (gan_syn, "GAN")):
            ax.hist(data[:, j], bins=50, range=(-4, 4), histtype="step",
                    density=True, label=label)
        ax.set_title(FEATURES[j])
    axes[0, 0].legend()
    plt.tight_layout()
    plt.savefig(FIGURES / "marginals.png", dpi=130)
    plt.close()

    (RESULTS / "stage2.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
