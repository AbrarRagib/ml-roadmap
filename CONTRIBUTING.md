# Contributing to Machine Learning Mastery

Thank you for considering a contribution! This project exists to be the clearest
open-source way to learn machine learning, and every improvement helps.

## Ways to contribute

- **Fix typos or unclear wording** in any chapter or docstring.
- **Add or improve exercises, quizzes, or interview questions.**
- **Implement a new from-scratch algorithm** in `src/mlmastery/`, following the
  style of the existing modules (type hints, docstrings, tests).
- **Add a notebook** that visualizes a concept.
- **Improve tests or CI.**
- **Report bugs or unclear explanations** by opening an issue.

## Ground rules

1. **Everything must run.** Notebooks execute top to bottom; scripts pass tests.
2. **Clarity over cleverness.** Prefer readable code with comments; this is a
   teaching repo, not a performance benchmark.
3. **No unexplained math or syntax.** If you introduce a formula or a Python
   idiom, explain it.
4. **Match the existing style.** Type hints, NumPy-style docstrings, PEP 8.

## Development setup

```bash
git clone https://github.com/your-username/machine-learning-mastery.git
cd machine-learning-mastery
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## Before you open a pull request

Run the full local quality gate — CI runs exactly these checks:

```bash
ruff check src tests        # lint
black --check src tests     # formatting
mypy src                    # type-checking
pytest --cov=mlmastery      # tests + coverage
```

Auto-fix lint and formatting issues with:

```bash
ruff check --fix src tests
black src tests
```

## Pull request checklist

- [ ] My code runs and `pytest` passes locally.
- [ ] I added tests for any new behavior.
- [ ] I added docstrings and comments where a learner would need them.
- [ ] `ruff`, `black`, and `mypy` all pass.
- [ ] My PR description explains *what* changed and *why*.

## Commit style

Use short, present-tense messages, optionally prefixed by scope:

```
docs: clarify bias-variance explanation in chapter 15
feat(src): add from-scratch KNN classifier
fix(tests): correct expected R² in regression test
```

## Code of Conduct

By participating, you agree to uphold our
[Code of Conduct](CODE_OF_CONDUCT.md). Be kind, be patient, assume good faith.

Thank you for making machine learning education better for everyone! 💙
