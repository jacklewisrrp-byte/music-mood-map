"""Build reports/report.pdf and reports/model_card.pdf from results/."""
import html
import json
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
s1, s2, s3, dr = (json.loads((R / f"{n}.json").read_text())
                  for n in ("stage1", "stage2", "stage3", "drift"))
ks = pd.read_csv(R / "k_selection.csv")
raw = pd.read_csv(R / "cluster_profiles_raw.csv", index_col=0)
z = pd.read_csv(R / "cluster_profiles_z.csv", index_col=0)
trade = pd.read_csv(R / "tradeoff.csv")
boost = pd.read_csv(R / "boost_sweep.csv")
interp = pd.read_csv(R / "interpolation.csv")
near = pd.read_csv(R / "gan_nearest.csv")

ST = getSampleStyleSheet()
ST["BodyText"].fontSize, ST["BodyText"].leading = 10, 13.5


def P(text):
    return Paragraph(text, ST["BodyText"])


def H(text, level=1):
    return Paragraph(text, ST[f"Heading{level}"])


def T(rows, widths=None, size=8.5):
    cell = ST["BodyText"].clone("cell", fontSize=size, leading=size + 2)
    table = Table([[Paragraph(html.escape(str(c), quote=False), cell) for c in r] for r in rows],
                  colWidths=widths, repeatRows=1)
    table.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8e8e8")),
        ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    return [Spacer(1, 4), table, Spacer(1, 6)]


def fig(name, width=16.5):
    path = ROOT / "figures" / f"{name}.png"
    w, h = ImageReader(str(path)).getSize()
    return Image(str(path), width * cm, width * cm * h / w)


def pm(pair, d=3):
    return f"{pair[0]:.{d}f} ± {pair[1]:.{d}f}"


def ci(triple, d=3):
    return f"{triple[0]:.{d}f} [{triple[1]:.{d}f}, {triple[2]:.{d}f}]"


MOODS = {0: "upbeat happy", 1: "calm acoustic", 2: "instrumental", 3: "intense dark"}
TEXT = {0: "Danceable, positive songs for a party or a good mood.",
        1: "Quiet, acoustic, low-energy tracks for relaxing.",
        2: "Mostly without vocals, typically electronic; the least popular group.",
        3: "Loud, fast, energetic tracks with low positivity."}
nul, nmi = s1["null"], s3["cluster_nmi"]
base, pop, fix = s3["sound_only"], s3["popularity_boosted"], s3["mitigated_quota5"]
q8 = trade[trade.min_niche == 8].iloc[0]
gan = s2["gan"]
vae1 = s2["beta_sweep"]["1.0"]


def report():
    story = [
        H("The Music Mood Map: do clusters follow popularity or sound?"),
        P("Machine Learning II, Final Research Project (RK2), variant 9. Author: [your name]."),
        H("1. Problem", 2),
        P("A streaming service wants mood playlists and suspects that its recommendations "
          "favour popular artists. The thesis to test is <i>clusters follow popularity, not "
          "sound</i>. <b>Verdict: the evidence is mostly against it.</b> Mood clusters are "
          "formed by sound and share almost no information with popularity. Popularity bias "
          "does appear, but it enters at the ranking step, when popularity is added to the "
          "score of the recommender."),
        H("2. Data", 2),
        P(f"Spotify audio features from TidyTuesday (2020-01-21), collected with the spotifyr "
          f"package: 32,833 playlist rows, {s1['n_tracks']:,} unique tracks after removing "
          "duplicates and rows without a title. Nine features: danceability, energy, "
          "loudness, speechiness, acousticness, instrumentalness, liveness, valence, tempo. "
          "Popularity, genre, release date and artist are never clustering inputs."),
        P(f"Groups for the audit: <b>niche</b> = artist outside the top 20% by mean track "
          f"popularity ({s3['niche_share']:.0%} of tracks); <b>latin</b> = track appears in a "
          f"latin playlist ({s3['latin_share']:.0%}). The data has no language or country "
          "column, so the latin flag is only a rough proxy for language and region."),
        fig("eda_corr", 9),
        P("Energy and loudness are strongly correlated and both are opposed to acousticness. "
          "Speechiness, instrumentalness and liveness are very skewed."),
        H("3. Stage 1: clustering and dimensionality reduction", 2),
        P("Features are standardised. Methods: k-means, Gaussian mixture (GMM) and DBSCAN; "
          "maps: PCA, t-SNE and UMAP. Criteria for k (mean of seeds 0-4):"),
        *T([["k", "Silhouette", "Davies-Bouldin", "Calinski-Harabasz", "GMM BIC"]] +
           [[int(r.k), f"{r.silhouette:.3f} ± {r.silhouette_sd:.3f}",
             f"{r.davies_bouldin:.2f}", f"{r.calinski_harabasz:.0f}", f"{r.bic:.0f}"]
            for r in ks.itertuples()]),
        P("<b>The criteria disagree.</b> Silhouette and Calinski-Harabasz prefer k = 2, "
          "Davies-Bouldin and BIC keep improving up to k = 10. We chose k = 4 as a "
          "compromise: it gives four readable moods and k-means stays stable. This is a "
          "product decision, not a discovered number of groups."),
        *T([["k", "k-means ARI over 20 bootstraps", "GMM ARI over 20 bootstraps"]] +
           [[k, pm(s1["stability"]["kmeans"][k]), pm(s1["stability"]["gmm"][k])]
            for k in s1["stability"]["kmeans"]]),
        *T([["Mood (share)", "Energy", "Val.", "Acou.", "Instr.", "Pop.",
             "Plain-language profile"]] +
           [[f"{MOODS[i]} ({z.loc[i, 'share']:.0%})", f"{raw.loc[i, 'energy']:.2f}",
             f"{raw.loc[i, 'valence']:.2f}", f"{raw.loc[i, 'acousticness']:.2f}",
             f"{raw.loc[i, 'instrumentalness']:.2f}",
             f"{raw.loc[i, 'track_popularity']:.0f}", TEXT[i]] for i in raw.index],
           [3.2 * cm, 1.4 * cm, 1.4 * cm, 1.5 * cm, 1.5 * cm, 1.7 * cm, 5.8 * cm]),
        P(f"Clusters barely match official genres: ARI {s1['kmeans']['ari_genre']:.3f}, NMI "
          f"{s1['kmeans']['nmi_genre']:.3f}. k-means and GMM agree weakly with each other "
          f"(ARI {s1['kmeans_vs_gmm_ari']:.2f}), and the GMM silhouette is "
          f"{s1['gmm']['silhouette']:.3f}. DBSCAN finds no density gaps: as eps grows, "
          "one component absorbs almost everything (largest share "
          + ", ".join(f"{d['largest_share']:.0%}" for d in s1["dbscan"]) + ")."),
        fig("embeddings", 15),
        P(f"The first two principal components keep only {s1['pca_explained_2d']:.0%} of "
          "variance. Distances between islands in t-SNE and UMAP are not reliable."),
        H("The trap: a null model", 3),
        *T([["Data given to k-means (k = 4)", "Silhouette", "Half-sample ARI"]] +
           [[label, pm([nul[n]["silhouette"], nul[n]["silhouette_sd"]]),
             pm([nul[n]["half_sample_ari"], nul[n]["half_sample_ari_sd"]])]
            for n, label in (("real", "real tracks"),
                             ("shuffled_columns", "columns shuffled independently"),
                             ("gaussian_same_cov", "one Gaussian, same covariance"))]),
        P("A single Gaussian blob has no clusters at all, yet k-means splits it almost as "
          "stably as the real data. Shuffled columns reach nearly the same silhouette. "
          "<b>So stability and a good-looking map do not prove that moods are natural "
          "groups.</b> The moods are a convenient cut through a continuum."),
        H("4. Stage 2: generative models", 2),
        P("Both models are conditional on playlist genre, so synthetic rows have labels. "
          "Features are mapped to normal scores (quantile transform fitted on the 80% "
          "training split). CVAE: two hidden layers of 128, latent dimension 4, 30 epochs, "
          "Gaussian reconstruction with variance 0.1. WGAN-GP: same width, noise dimension "
          "16, 2,500 generator steps, 5 critic steps each, penalty 10. All numbers are mean "
          "± standard deviation over 5 seeds."),
        *T([["beta", "Recon. MSE", "KL", "C2ST AUC", "Wasserstein", "Mode JS",
             "TSTR acc."]] +
           [[b, pm(r["recon_mse"]), pm(r["kl"], 2), pm(r["c2st_auc"]),
             pm(r["wasserstein"]), pm(r["mode_js"]), pm(r["tstr_acc"])]
            for b, r in s2["beta_sweep"].items()], size=7.5),
        P("Raising beta lowers KL and raises reconstruction error. All four latent "
          "dimensions stay active (KL above 0.1), so there is no posterior collapse. "
          "Samples are most realistic (lowest C2ST) at small and medium beta; very small "
          "beta leaves a gap between the prior and the encoded data."),
        fig("latent", 15.5),
        P("Interpolating in latent space from the average calm track to the average "
          "energetic track, decoded as pop; nearest real track at each step:"),
        *T([list(interp.columns)] + interp.values.tolist(), size=7.5),
        *T([["Quality and safety (5 seeds)", "CVAE, beta = 1", "WGAN-GP"]] +
           [[label, pm(vae1[k]), pm(gan[k])] for k, label in (
               ("c2st_auc", "Real-vs-synthetic AUC (0.5 is ideal)"),
               ("wasserstein", "Mean per-feature Wasserstein distance"),
               ("modes_missing", "Missing modes out of 30"),
               ("mode_js", "Jensen-Shannon distance of mode shares"),
               ("tstr_acc", "Genre accuracy, train synthetic / test real"),
               ("dcr_median_syn", "Median distance to closest training row"),
               ("too_close_share", "Share closer than the holdout 5th percentile"))] +
           [["Train real / test real accuracy", pm(s2["trtr_acc"]), "same"],
            ["Median holdout-to-train distance", f"{vae1['dcr_median_holdout'][0]:.3f}",
             "same"]]),
        P("<b>Mode collapse test:</b> real training data is split into 30 k-means modes; a "
          "mode is missing if the generator fills less than 20% of its expected share. No "
          f"mode is missing for either model. <b>Did synthetic data help? No.</b> A genre "
          f"classifier trained on synthetic rows reaches {gan['tstr_acc'][0]:.2f} against "
          f"{s2['trtr_acc'][0]:.2f} for real rows (majority class "
          f"{s2['majority_acc']:.2f}). The AUC near 0.9 or above shows that synthetic rows "
          "are still easy to detect."),
        P("<b>Privacy:</b> WGAN rows are farther from training rows than real holdout rows "
          "are. CVAE rows at beta = 1 are slightly closer in the median but show no "
          "near-copies by the 5th percentile rule. This check does not prove privacy."),
        fig("marginals", 13),
        P("Nearest real tracks to the first eight WGAN samples (distance in normal-score "
          "space):"),
        *T([list(near.columns)] + near.values.tolist(), size=7.5),
        H("5. Stage 3: bias in clusters and recommendations", 2),
        P("Do clusters follow popularity? Normalised mutual information between cluster and: "
          f"genre {nmi['genre']:.3f}, popularity quartile {nmi['popularity_quartile']:.3f}, "
          f"niche flag {nmi['niche_flag']:.3f}, latin flag {nmi['latin_flag']:.3f}, decade "
          f"{nmi['decade']:.3f}. Mean popularity does differ between clusters (instrumental "
          "is lowest), but cluster membership tells very little about popularity."),
        P(f"<b>Proxy features.</b> A random forest on sound alone predicts niche with AUC "
          f"{pm(s3['proxy']['niche']['auc'])} (main proxy: "
          f"{s3['proxy']['niche']['top_features'][0][0]}) and latin with AUC "
          f"{pm(s3['proxy']['latin']['auc'])} (main proxy: "
          f"{s3['proxy']['latin']['top_features'][0][0]}). Removing the popularity or "
          "genre columns therefore does not make the system blind to these groups."),
        P("The recommender returns 10 nearest tracks from a pool of 200. The problem case "
          "adds popularity/100 (weight 1) to the negative distance. The first mitigation "
          "forces at least 5 of 10 niche results. Values are estimates with 95% bootstrap "
          "intervals (1,000 resamples) on 4,000 query tracks."),
        *T([["Metric", "Sound only", "Popularity boost", "Boost + quota 5"]] +
           [[label, ci(base[k]), ci(pop[k]), ci(fix[k])] for k, label in (
               ("exposure_ratio", "Niche exposure ratio (parity 1)"),
               ("coverage_parity_ratio", "Niche/popular coverage ratio (parity 1)"),
               ("genre_precision", "Genre precision@10"),
               ("quality_gap_niche", "Precision gap, niche minus popular queries"),
               ("quality_gap_latin", "Precision gap, latin minus other"),
               ("quality_gap_niche_latin", "Precision gap, niche AND latin vs rest"),
               ("coverage_ratio_niche_latin", "Coverage of niche AND latin vs all"))],
           [5.6 * cm, 3.7 * cm, 3.7 * cm, 3.5 * cm], size=8),
        P(f"Sound-only ranking is at parity on exposure. The boost cuts niche exposure to "
          f"{pop['exposure_ratio'][0]:.2f} and halves the coverage ratio. A quota of 5 "
          f"helps only a little, because the boosted lists already often contain 5 niche "
          f"tracks; a quota of 8 is needed for parity (exposure {q8.exposure_ratio:.2f}, "
          f"precision {q8.genre_precision:.3f}). Latin queries get clearly worse "
          "genre matching under every ranking, so the quota does not fix that gap."),
        fig("tradeoff", 16),
        P("Accuracy and fairness do not strongly conflict here: the real price of the quota "
          f"is lower mean popularity of results ({boost[boost.boost == 1].mean_popularity.iloc[0]:.1f}"
          f" to {q8.mean_popularity:.1f}), which a business may care about. Exposure parity "
          "was chosen because the complaint is about who gets shown. It does not guarantee "
          "equal quality for every query group, as the latin gap shows."),
        H("6. Stage 4: deployment and monitoring", 2),
        P("FastAPI with /predict and /health, Pydantic validation, Dockerfile, pytest tests, "
          "GitHub Actions (flake8, pytest, docker build) and MLflow logging. The API uses "
          "sound-only ranking with a default niche quota of 0.8. Drift reference: releases "
          f"before 2019 ({dr['n_old']:,} tracks); current: 2019-2020 ({dr['n_new']:,}). "
          "PSI above 0.1 is a warning, above 0.25 an alert."),
        *T([["Feature", "Random halves PSI / KS", "New releases PSI / KS",
             "Simulated shift PSI / KS"]] +
           [[f] + [f"{dr[n][f]['psi']:.3f} / {dr[n][f]['ks']:.3f}" for n in
                   ("control_random_halves", "new_releases", "simulated_shift")]
            for f in dr["new_releases"]]),
        P("Real new releases raise no PSI alert although KS p-values are tiny: with many "
          "rows, KS detects differences too small to matter. The simulated shift (+2.5 dB "
          "loudness, 60% less acousticness) is caught on exactly the two changed features. "
          "This is data drift. Concept drift (a change in what listeners call similar) "
          "cannot be seen without listening feedback."),
        H("7. Limitations", 2),
        P("The data is a 2020 playlist sample, not a full catalogue, and popularity is one "
          "snapshot. Genre comes from playlists. The latin flag is not a language label. "
          "Genre precision is a weak stand-in for user satisfaction. Query bootstrap does "
          "not include uncertainty from how the dataset was collected. The niche label uses "
          "only the tracks present in this sample, so a famous artist with older or "
          "little-streamed versions can be marked niche. Models were small "
          "and not tuned much."),
        H("8. Case study: the Netflix Prize", 2),
        P("In 2006 Netflix released about 100 million ratings from about 480,000 "
          "subscribers and offered one million dollars for a 10% better recommender. Names "
          "were replaced by numbers. Narayanan and Shmatikov showed that this was not "
          "anonymity: knowing about eight ratings of a person, with dates known only "
          "roughly and some of them wrong, was enough to single out almost every record. "
          "They linked some records to public IMDb reviews, which could reveal private "
          "matters such as political or sexual preferences. A lawsuit followed and in 2010 "
          "Netflix cancelled the planned second contest."),
        P("The reason is that taste data is sparse: the combination of items is itself an "
          "identifier. Removing names does not remove identity, in the same way that "
          "removing genre and popularity columns did not stop sound from predicting them "
          "(section 5). Our project uses only track features, so no listener can be "
          "identified. If the service adds listening histories, it should not publish "
          "row-level data, should aggregate, and should test linkage attacks before any "
          "release. Our nearest-neighbour check is only a first screen: it detects copied "
          "rows, not what an attacker with outside knowledge can infer."),
        PageBreak(),
        H("9. Essay: my project in 2030", 2),
        P("By 2030 I expect mood search to be run by audio foundation models. Instead of "
          "nine hand-made features, a model will embed the raw waveform together with "
          "lyrics in many languages, and a listener will type 'something calm for a night "
          "bus in Almaty'. This would fix a weakness of my project: valence and energy are "
          "crude summaries and they say nothing about language. It would not fix the main "
          "lesson. A richer embedding space is still a continuum, and someone will still "
          "choose how many moods to cut it into."),
        P("Generative music will change the catalogue itself. When a large share of new "
          "uploads can be synthetic, drift monitoring must watch not only loudness and "
          "tempo but also the share of generated tracks, and fairness must include human "
          "artists competing with endless cheap supply. Labelling synthetic content, which "
          "the EU AI Act already addresses through transparency duties, should be a field "
          "in the catalogue."),
        P("Regulation of recommenders will probably become more concrete. The EU Digital "
          "Services Act already requires online platforms to explain the main parameters "
          "of recommendation, and the largest ones to offer an option without profiling. I "
          "expect audits of exposure for small artists to become normal. My exposure ratio "
          "and coverage ratio are simple enough to publish in such a report."),
        P("Edge AI will let the phone keep listening history and compute similarity "
          "locally, sending no personal data to the server. After the Netflix case this is "
          "the direction I would choose. The catalogue index could be downloaded in "
          "compressed form, and only anonymous aggregate statistics returned."),
        P("Explainability must become part of the product: 'recommended because it has "
          "similar energy and acousticness; 8 of 10 results are from less known artists'. "
          "Such a sentence is honest only if it describes the real ranking, including any "
          "popularity boost. In 2030 I would still want a person to own the decision about "
          "how much popularity should weigh, because no metric chooses that value for us."),
        H("AI use statement", 2),
        P("Code, figures and report text were generated with an AI assistant (Claude). The "
          "author must review, run and be able to explain them."),
    ]
    SimpleDocTemplate(str(ROOT / "reports" / "report.pdf"), pagesize=A4,
                      leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.6 * cm,
                      bottomMargin=1.6 * cm).build(story)


def model_card():
    rows = [
        ["Field", "Content"],
        ["Model", "Find-similar-tracks service v1.0.0: standardised 9 audio features, "
                  "Euclidean nearest neighbours, k-means (k = 4) mood label, niche quota 0.8."],
        ["Intended use", "Suggest similar tracks and draft mood playlists with human review."],
        ["Out of scope", "Judging artist quality, deciding payments or promotion, profiling "
                         "listeners or inferring their emotions or health."],
        ["Data", f"{s1['n_tracks']:,} tracks from Spotify playlists (TidyTuesday, 2020). No "
                 "listener data. No language or country labels."],
        ["Mood quality", f"Silhouette {s1['kmeans']['silhouette']:.3f}, barely above null "
                         "data. Moods are a convenient split, not natural classes."],
        ["Recommendation quality", f"Genre precision@10, sound only: "
                                   f"{ci(base['genre_precision'])}."],
        ["Fairness", f"Niche exposure ratio: sound only {ci(base['exposure_ratio'])}; with "
                     f"popularity boost {ci(pop['exposure_ratio'])}. Latin precision gap, "
                     f"sound only: {ci(base['quality_gap_latin'])}."],
        ["Known weaknesses", "Worse genre match for latin and niche-latin queries, not "
                             "fixed by the quota. Audio features ignore lyrics, language "
                             "and culture. Quota can push slightly less similar tracks."],
        ["Who could be harmed", "Niche artists if popularity is boosted; latin listeners "
                                "through weaker matches; users who trust mood names as facts."],
        ["Monitoring", "PSI and KS per feature on each release batch; alert at PSI above "
                       "0.25. Recheck exposure ratio after every model change."],
        ["Rollback", "Redeploy the previous Docker image tag; see README."],
        ["Sign-off", "Acceptable as a course prototype and playlist aid with human review. "
                     "Not ready for production without user feedback data and a language audit."],
    ]
    SimpleDocTemplate(str(ROOT / "reports" / "model_card.pdf"), pagesize=A4,
                      leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.5 * cm,
                      bottomMargin=1.5 * cm).build(
        [H("Model Card: Music Mood Map"), *T(rows, [4 * cm, 13.3 * cm], size=9.5)])


if __name__ == "__main__":
    report()
    model_card()
