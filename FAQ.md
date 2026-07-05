# ❓ Frequently Asked Questions

## Getting started

**Q: I'm a complete beginner. Where do I start?**
Start at Chapter 01 and go in order. If your Python is rusty, spend time on
Chapter 02. Don't skip the math chapters (03–05) — they make everything after
them click.

**Q: How much math do I really need?**
High-school algebra to begin. Calculus and linear algebra are taught from scratch
in the foundation chapters, with intuition first. You do not need a math degree.

**Q: Do I need a powerful computer or a GPU?**
No, not for chapters 01–19. Everything runs on a laptop CPU. For deep learning
(20–26), use a free GPU on Google Colab or Kaggle.

**Q: How long does the whole course take?**
Roughly 6 months part-time (~10 hours/week). See the timeline in the README.
Go at your own pace — chapters are self-contained.

## Philosophy

**Q: Why implement algorithms from scratch if scikit-learn exists?**
Because building it once, by hand, is the fastest way to actually understand what
an algorithm does. After you've implemented Linear Regression with NumPy and seen
it match scikit-learn, you'll never treat `.fit()` as magic again. In real work,
you use the library — but now you understand it.

**Q: Should I memorize the code?**
No. Understand the *ideas*. You should be able to explain why gradient descent
moves the weights the way it does, not recite the loop from memory.

## Practical

**Q: A notebook / import fails. What do I do?**
1. Confirm your environment is active and dependencies are installed
   (`pip install -e ".[dev]"` then `pip install -r requirements.txt`).
2. Run `pytest` to confirm the core package works.
3. If it still fails, open an issue with the full error message.

**Q: Which deep-learning framework does this use, PyTorch or TensorFlow?**
Both appear. Concepts are framework-agnostic; chapters show the idea from scratch
first, then in a library. Install whichever you prefer.

**Q: Can I use this for teaching or in my company?**
Yes. It's MIT-licensed — free for personal, educational, and commercial use.

## Career

**Q: Is this enough to get an ML/data-science job?**
It covers the fundamentals, the practical tooling, and interview prep that junior
roles expect. Combine it with the capstone projects to build a portfolio, and
you'll be well prepared. No single resource guarantees a job, but this gives you
a strong, demonstrable foundation.

**Q: How do I use this for interview prep?**
Every chapter ends with 20 interview questions and detailed answers. There's also
a dedicated [`interview/`](interview/) bank and coding problems.

## Contributing

**Q: I found a typo / a clearer explanation. Can I help?**
Please do! See [CONTRIBUTING.md](CONTRIBUTING.md). Fixing typos and improving
explanations are perfect first contributions.

**Q: I want to add a new algorithm. How?**
Use the existing modules in `src/mlmastery/` as templates: type hints,
NumPy-style docstrings, and a matching test that compares against scikit-learn.
