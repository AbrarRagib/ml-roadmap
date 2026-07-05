# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Planned
- Fill remaining scaffolded chapters (02–09, 11–29) to the full 14-part template.
- Add from-scratch KNN, Decision Tree, Naive Bayes, K-Means, and PCA to `src/`.
- Add end-to-end capstone project code under `projects/`.

## [0.1.0] - 2026-07-05

### Added
- Project scaffold: full 30-chapter `book/` structure and repository layout.
- `mlmastery` installable package with from-scratch implementations:
  - `LinearRegression` (normal equation + gradient descent).
  - `LogisticRegression` (binary, gradient descent, stable sigmoid).
  - `metrics` (MSE, RMSE, MAE, R², accuracy, precision, recall, F1, confusion matrix).
  - `preprocessing` (`StandardScaler`, `train_test_split`).
- Full unit-test suite (16 tests) verifying implementations against scikit-learn.
- GitHub Actions CI: Ruff, Black, mypy, and pytest across Python 3.10–3.12.
- Complete root documentation: README, ROADMAP, FAQ, RESOURCES, CONTRIBUTING,
  CODE_OF_CONDUCT, SECURITY, LICENSE.
- Fully authored **Chapter 01 — Introduction** and **Chapter 10 — Regression**.
- Runnable linear-regression notebook and reusable chapter template.
- Chapter scaffolder script (`scripts/scaffold_chapter.py`).

[Unreleased]: https://github.com/your-username/machine-learning-mastery/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/your-username/machine-learning-mastery/releases/tag/v0.1.0
