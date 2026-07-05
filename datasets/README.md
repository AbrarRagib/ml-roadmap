# Datasets

This folder holds datasets used across chapters and projects. Large raw files are
git-ignored (see `.gitignore`) — download them on demand instead of committing them.

## Built-in (no download, ship with scikit-learn)
- **Iris**, **Wine**, **Breast Cancer**, **Diabetes**, **Digits** — via `sklearn.datasets.load_*`.

## Fetched on demand (require internet, cached locally by scikit-learn)
- **California Housing** — `fetch_california_housing()`
- **20 Newsgroups** — `fetch_20newsgroups()`
- **Olivetti Faces**, **LFW** — face datasets.

## External (download separately)
- **Titanic** (Kaggle / seaborn), **MNIST** / **Fashion-MNIST** (Keras / OpenML),
  **CIFAR-10** (Keras), **IMDB** reviews (Keras / Hugging Face).

## Custom CSVs
Place your own `*.csv` here. They're ignored by git by default; force-add a small
teaching CSV with `git add -f datasets/my_small_example.csv` if you want it tracked.
