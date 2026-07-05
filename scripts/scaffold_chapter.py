#!/usr/bin/env python3
"""Scaffold chapter README files from the shared template.

Usage
-----
    python scripts/scaffold_chapter.py            # scaffold all missing chapters
    python scripts/scaffold_chapter.py --force    # overwrite existing scaffolds

Fully-authored chapters (01, 10) are never overwritten. Each generated file
follows the 14-part structure in ``book/TEMPLATE_CHAPTER.md`` so contributors can
fill it in consistently.
"""

from __future__ import annotations

import argparse
from pathlib import Path

# (number, slug, human-readable title)
CHAPTERS: list[tuple[int, str, str]] = [
    (1, "introduction", "Introduction to Machine Learning"),
    (2, "python-review", "Python Review"),
    (3, "linear-algebra", "Linear Algebra"),
    (4, "statistics", "Statistics"),
    (5, "probability", "Probability"),
    (6, "data-preprocessing", "Data Preprocessing"),
    (7, "data-visualization", "Data Visualization"),
    (8, "feature-engineering", "Feature Engineering"),
    (9, "supervised-learning", "Supervised Learning"),
    (10, "regression", "Regression"),
    (11, "classification", "Classification"),
    (12, "unsupervised-learning", "Unsupervised Learning"),
    (13, "clustering", "Clustering"),
    (14, "dimensionality-reduction", "Dimensionality Reduction"),
    (15, "model-evaluation", "Model Evaluation"),
    (16, "ensemble-learning", "Ensemble Learning"),
    (17, "anomaly-detection", "Anomaly Detection"),
    (18, "time-series", "Time Series"),
    (19, "recommendation-systems", "Recommendation Systems"),
    (20, "introduction-to-deep-learning", "Introduction to Deep Learning"),
    (21, "neural-networks", "Neural Networks"),
    (22, "cnn", "Convolutional Neural Networks"),
    (23, "rnn", "Recurrent Neural Networks"),
    (24, "transformers", "Transformers"),
    (25, "llms", "Large Language Models"),
    (26, "reinforcement-learning", "Reinforcement Learning"),
    (27, "mlops", "MLOps"),
    (28, "model-deployment", "Model Deployment"),
    (29, "cloud-ml", "Cloud ML"),
    (30, "capstone-projects", "Capstone Projects"),
]

# Chapters that are hand-written and must never be overwritten by the scaffolder.
AUTHORED = {1, 10}

SECTIONS = [
    (
        "1. Theory",
        "Plain-English intuition and motivation for this topic — the *why* before the *how*.",
    ),
    (
        "2. Mathematics",
        "The key formulas, each symbol explained. Nothing left unexplained.",
    ),
    (
        "3. Visual explanation",
        "A diagram or plot that makes the idea concrete (link the notebook).",
    ),
    (
        "4. Python implementation",
        "A minimal, commented implementation with NumPy / the standard library.",
    ),
    (
        "5. Scikit-learn implementation",
        "The same task done idiomatically with the relevant library.",
    ),
    (
        "6. From-scratch implementation",
        "Reference implementation in `src/mlmastery/`, explained.",
    ),
    ("7. Real-world example", "Apply the method to a real dataset, end to end."),
    ("8. Best practices", "What experienced practitioners do; sensible defaults."),
    ("9. Common mistakes", "Traps beginners fall into and how to avoid them."),
    (
        "10. Performance discussion",
        "Complexity, scaling, and library-vs-scratch trade-offs.",
    ),
    ("11. Exercises", "5+ progressively harder exercises."),
    ("12. Mini project", "A small self-contained project applying this chapter."),
    ("13. Interview questions", "20 questions with detailed answers."),
    ("14. Further reading", "Links into `RESOURCES.md` and specific references."),
]


def render(number: int, title: str) -> str:
    """Return the markdown for a scaffolded chapter README."""
    lines = [
        f"# Chapter {number:02d} — {title}",
        "",
        "> _One-sentence summary — replace me._",
        "",
        "**Prerequisites:** _list earlier chapters._  ",
        "**You will be able to:** _3–5 concrete skills._",
        "",
        "> ℹ️ **Status: scaffolded.** This chapter's structure is ready; content is being"
        " written. See [`book/TEMPLATE_CHAPTER.md`](../TEMPLATE_CHAPTER.md) and the fully"
        " authored [Chapter 01](../chapter-01-introduction/) and"
        " [Chapter 10](../chapter-10-regression/) for the target quality bar."
        " Contributions welcome — see [`CONTRIBUTING.md`](../../CONTRIBUTING.md).",
        "",
        "---",
        "",
    ]
    for heading, hint in SECTIONS:
        lines.append(f"## {heading}")
        lines.append("")
        lines.append(f"_{hint}_")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force", action="store_true", help="overwrite existing scaffolded READMEs"
    )
    args = parser.parse_args()

    # scripts/ is one level under the repo root.
    book_dir = Path(__file__).resolve().parent.parent / "book"
    created, skipped = 0, 0

    for number, slug, title in CHAPTERS:
        chapter_dir = book_dir / f"chapter-{number:02d}-{slug}"
        chapter_dir.mkdir(parents=True, exist_ok=True)
        readme = chapter_dir / "README.md"

        if number in AUTHORED and readme.exists():
            skipped += 1
            continue
        if readme.exists() and not args.force:
            skipped += 1
            continue

        readme.write_text(render(number, title), encoding="utf-8")
        created += 1
        print(f"  wrote {readme.relative_to(book_dir.parent)}")

    print(f"\nDone. Created/updated {created}, skipped {skipped}.")


if __name__ == "__main__":
    main()
