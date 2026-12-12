import nbformat as nbf

nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
show = "from IPython.display import Image, display\n"
nb.cells = [
    md("# The Music Mood Map\nML II final project, variant 9. Running all cells rebuilds "
       "every number in `results/` and every figure (about 20 minutes on 2 CPU cores). "
       "The code lives in `src/`."),
    code("import os, sys, json\nimport pandas as pd\nos.chdir('..')\nsys.path.insert(0, '.')\n"
         + show),
    md("## Data and EDA"),
    code("from src.data import load_tracks, FEATURES\ndf = load_tracks()\nprint(df.shape)\n"
         "df[FEATURES + ['track_popularity', 'year']].describe().T"),
    md("## Stage 1: clustering, dimensionality reduction, stability, null model"),
    code("from src import stage1\nstage1.main()"),
    code("for f in ['eda_hist', 'eda_corr', 'k_selection', 'embeddings']:\n"
         "    display(Image(f'figures/{f}.png'))"),
    md("The silhouette is low and the null models get close to the real value: the four "
       "moods are a **useful partition of a continuum**, not natural groups."),
    md("## Stage 2: conditional VAE (beta sweep) and conditional WGAN-GP"),
    code("from src import stage2\nstage2.main()"),
    code("display(Image('figures/latent.png'), Image('figures/marginals.png'))\n"
         "display(pd.read_csv('results/interpolation.csv'), "
         "pd.read_csv('results/gan_nearest.csv'))"),
    md("## Stage 3: fairness of the recommender"),
    code("from src import stage3\nstage3.main()\ndisplay(Image('figures/tradeoff.png'))"),
    md("## Stage 4: drift (the API, tests and CI are in `src/api.py`, `tests/`, `.github/`)"),
    code("from src import drift\ndrift.main()"),
]
nb.metadata.kernelspec = {"name": "python3", "display_name": "Python 3",
                          "language": "python"}
nbf.write(nb, "notebooks/music_mood_map.ipynb")
