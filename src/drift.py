"""Drift check: PSI and two-sample KS test per feature."""
import json

import numpy as np
from scipy.stats import ks_2samp

from src.data import FEATURES, RESULTS, load_tracks

PSI_WARN, PSI_ALERT = 0.1, 0.25


def psi(reference, current, bins=10):
    """Population Stability Index with quantile bins taken from the reference."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))[1:-1]
    share = [np.bincount(np.searchsorted(edges, a, side="right"),
                         minlength=len(edges) + 1) / len(a)
             for a in (reference, current)]
    p, q = (np.clip(s, 1e-4, None) for s in share)
    return float(np.sum((q - p) * np.log(q / p)))


def report(reference, current):
    out = {}
    for f in FEATURES:
        value = psi(reference[f].to_numpy(), current[f].to_numpy())
        ks = ks_2samp(reference[f], current[f])
        out[f] = {"psi": value, "ks": float(ks.statistic), "p": float(ks.pvalue),
                  "status": "alert" if value > PSI_ALERT
                  else "warn" if value > PSI_WARN else "ok"}
    return out


def main():
    df = load_tracks()
    old, new = df[df.year < 2019], df[df.year >= 2019]
    half = df.sample(frac=0.5, random_state=0)
    shifted = new.copy()
    # simulated "loudness war" release wave with more electronic production
    shifted["loudness"] = shifted.loudness + 2.5
    shifted["acousticness"] = shifted.acousticness * 0.4
    out = {"n_old": len(old), "n_new": len(new),
           "control_random_halves": report(half, df.drop(half.index)),
           "new_releases": report(old, new),
           "simulated_shift": report(old, shifted)}
    (RESULTS / "drift.json").write_text(json.dumps(out, indent=2))
    for name in ("control_random_halves", "new_releases", "simulated_shift"):
        print(name)
        for f, r in out[name].items():
            print(f"  {f:17s} psi={r['psi']:.3f} ks={r['ks']:.3f} "
                  f"p={r['p']:.1e} {r['status']}")


if __name__ == "__main__":
    main()
