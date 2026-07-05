# Chapter 01 — Introduction to Machine Learning

> Machine learning is the science of getting computers to improve at a task by
> learning from data, instead of being explicitly programmed with rules.

**Prerequisites:** none.
**You will be able to:**
- Explain what machine learning is and how it differs from traditional programming.
- Distinguish AI vs ML vs Deep Learning.
- Name the main types of learning and give an example of each.
- Describe the end-to-end machine learning workflow.

---

## 1. Theory

### Traditional programming vs machine learning

In **traditional programming**, a human writes explicit rules. You give the
computer *rules + data*, and it produces *answers*:

```text
Rules  +  Data   ──▶  Program  ──▶  Answers
```

For some problems this works perfectly (a tax calculator, a sorting function).
But how would you write explicit rules to decide whether a photo contains a cat?
You would need thousands of rules about whiskers, ears, fur, poses, lighting…
and you'd still fail.

**Machine learning flips the arrows.** You give the computer *data + answers*
(examples), and it produces the *rules* (a model):

```text
Data  +  Answers  ──▶  Learning algorithm  ──▶  Model (the learned rules)
```

Then you use that model to make predictions on new, unseen data.

> **Key idea:** ML is useful precisely when the rules are too complex, too
> numerous, or too fuzzy for a human to write by hand — but examples are plentiful.

### A one-line definition

> A computer program learns from **experience E** with respect to a **task T** and
> a **performance measure P**, if its performance on T, as measured by P, improves
> with experience E. — *Tom Mitchell*

For spam detection: **T** = classify emails as spam/not-spam, **E** = a labeled
set of past emails, **P** = classification accuracy.

## 2. Mathematics

At its heart, supervised learning tries to find a function **f** that maps inputs
**X** to outputs **y**:

$$
y \approx f(X)
$$

- **X** is the input, a matrix of shape *(n_samples, n_features)*. Each row is one
  example; each column is one measured property (a *feature*).
- **y** is the target we want to predict, a vector of length *n_samples*.
- **f** is the model. Learning means searching for the **f** that best fits the
  data while still working on new data.

"Best fit" is made precise by a **loss function** *L(y, f(X))* that measures how
wrong the predictions are. Learning is the optimization problem:

$$
f^* = \arg\min_{f} \; L\big(y, f(X)\big)
$$

Read this as: "find the function *f* that makes the loss as small as possible."
Every algorithm in this course is a different choice of the *shape* of *f* and a
different way of solving this minimization.

## 3. Visual explanation

```mermaid
graph LR
    subgraph "Traditional Programming"
        R[Rules] --> P1[Program]
        D1[Data] --> P1
        P1 --> A1[Answers]
    end
    subgraph "Machine Learning"
        D2[Data] --> M[Learning Algorithm]
        A2[Answers] --> M
        M --> R2[Model / Rules]
    end
```

### AI vs ML vs Deep Learning

These terms are nested, not synonyms:

```mermaid
graph TD
    AI[Artificial Intelligence<br/>any technique that makes machines act 'smart'] --> ML
    ML[Machine Learning<br/>systems that learn from data] --> DL
    DL[Deep Learning<br/>ML using deep neural networks]
```

- **Artificial Intelligence (AI):** the broad goal of building intelligent
  machines. Includes rule-based systems, search, planning, and ML.
- **Machine Learning (ML):** a subset of AI where systems learn patterns from
  data rather than following hand-written rules.
- **Deep Learning (DL):** a subset of ML using multi-layer neural networks;
  excels at images, audio, and text.

## 4. Types of machine learning

| Type | You give it | It learns to | Example |
|------|-------------|--------------|---------|
| **Supervised** | Inputs **and** labels | Predict labels for new inputs | Spam detection, house prices |
| **Unsupervised** | Inputs only | Find structure/groups | Customer segmentation |
| **Semi-supervised** | A few labels + many unlabeled | Use both to predict labels | Labeling large image sets cheaply |
| **Reinforcement** | An environment + rewards | Take actions that maximize reward | Game playing, robotics |

Supervised learning splits further into:

- **Regression** — predict a continuous number (price, temperature).
- **Classification** — predict a category (spam/not-spam, digit 0–9).

## 5. The machine learning workflow

Real projects follow a repeatable cycle. Most of your time is *not* the modeling.

```mermaid
graph LR
    A[1. Define the problem] --> B[2. Collect data]
    B --> C[3. Explore & clean data]
    C --> D[4. Feature engineering]
    D --> E[5. Split train/val/test]
    E --> F[6. Train models]
    F --> G[7. Evaluate]
    G --> H{Good enough?}
    H -- No --> D
    H -- Yes --> I[8. Deploy]
    I --> J[9. Monitor & maintain]
    J --> B
```

1. **Define the problem** — what are you predicting, and what does success mean?
2. **Collect data** — the fuel; more relevant data usually beats a fancier model.
3. **Explore & clean** — handle missing values, outliers, and errors (Chapter 06).
4. **Feature engineering** — turn raw data into informative inputs (Chapter 08).
5. **Split** — hold out data you never train on, so you can estimate real-world
   performance honestly.
6. **Train** — fit one or more models.
7. **Evaluate** — measure with the right metric (Chapter 15).
8. **Deploy** — serve the model to users (Chapter 28).
9. **Monitor** — data changes over time (*drift*); models decay (Chapter 27).

## 6. Best practices

- **Start simple.** A linear model or a small tree is a baseline you must beat.
- **Look at your data** before modeling. Bad data breaks good models.
- **Never touch the test set** until the very end. It's your only honest estimate.
- **Measure the right thing.** Accuracy is misleading on imbalanced data.

## 7. Common mistakes

- **Data leakage** — letting information from the test set (or the future) sneak
  into training. It produces amazing scores that collapse in production.
- **Optimizing the wrong metric** — 99% accuracy sounds great until you learn 99%
  of emails aren't spam, so predicting "never spam" gets 99% too.
- **Jumping to deep learning** — for tabular data, gradient-boosted trees usually
  win with far less effort.
- **Ignoring the baseline** — always compare against "predict the average / the
  majority class."

## 8. Exercises

1. Give three real-world problems that are a **good** fit for ML and three that
   are a **bad** fit. Explain why.
2. For each, label it supervised/unsupervised/reinforcement: (a) grouping news
   articles by topic without labels, (b) predicting tomorrow's temperature,
   (c) a robot learning to walk via trial and error.
3. Using Mitchell's definition, write out T, E, and P for a movie recommender.
4. Explain data leakage to a friend in two sentences.
5. Why do we hold out a test set instead of evaluating on training data?

## 9. Mini project

**"Is this ML?" triage.** Take five problems from your own life or work. For each,
write: (a) is ML appropriate? (b) what would X and y be? (c) what data would you
need? (d) what metric would define success? This habit — framing before coding —
is what separates strong practitioners from tutorial-followers.

## 10. Interview questions

<details>
<summary><b>1. What is machine learning?</b></summary>

A field where systems learn patterns from data to make predictions or decisions,
improving with experience instead of following explicitly programmed rules.
</details>

<details>
<summary><b>2. How does ML differ from traditional programming?</b></summary>

Traditional programming takes rules + data and outputs answers. ML takes data +
answers and outputs the rules (a model). ML shines when rules are too complex to
hand-write but examples are available.
</details>

<details>
<summary><b>3. Explain AI vs ML vs Deep Learning.</b></summary>

They are nested. AI is the broad goal of intelligent machines; ML is a subset that
learns from data; DL is a subset of ML using deep neural networks.
</details>

<details>
<summary><b>4. Name the main types of learning.</b></summary>

Supervised (labeled data), unsupervised (no labels, find structure),
semi-supervised (few labels + many unlabeled), and reinforcement (learn from
rewards in an environment).
</details>

<details>
<summary><b>5. Regression vs classification?</b></summary>

Both are supervised. Regression predicts a continuous value; classification
predicts a discrete category.
</details>

<details>
<summary><b>6. What is a feature? A label?</b></summary>

A feature is an input variable (a column of X). A label is the target output (y)
we're trying to predict in supervised learning.
</details>

<details>
<summary><b>7. What is a loss function?</b></summary>

A function measuring how wrong a model's predictions are. Training minimizes it.
</details>

<details>
<summary><b>8. What is data leakage and why is it dangerous?</b></summary>

When information unavailable at prediction time (or from the test set) leaks into
training. It inflates offline metrics and causes failure in production.
</details>

<details>
<summary><b>9. Why hold out a test set?</b></summary>

To get an honest, unbiased estimate of how the model performs on unseen data.
Evaluating on training data measures memorization, not generalization.
</details>

<details>
<summary><b>10. Why is accuracy misleading on imbalanced data?</b></summary>

A trivial model predicting the majority class can score high accuracy while being
useless. Use precision, recall, F1, or ROC-AUC instead.
</details>

<details>
<summary><b>11. What does "generalization" mean?</b></summary>

A model's ability to perform well on new, unseen data rather than just the data it
was trained on.
</details>

<details>
<summary><b>12. Give a supervised and unsupervised example for the same dataset.</b></summary>

On customer data: supervised = predict who will churn (labeled); unsupervised =
segment customers into groups (no labels).
</details>

<details>
<summary><b>13. What is reinforcement learning?</b></summary>

An agent learns to take actions in an environment to maximize cumulative reward,
learning by trial and error rather than from labeled examples.
</details>

<details>
<summary><b>14. Why start with a simple baseline?</b></summary>

It's fast, interpretable, and sets the bar a complex model must beat to justify
its cost. Often the baseline is surprisingly hard to beat.
</details>

<details>
<summary><b>15. What are the steps of an ML project?</b></summary>

Define problem → collect data → explore/clean → feature-engineer → split → train →
evaluate → deploy → monitor, iterating as needed.
</details>

<details>
<summary><b>16. What is model deployment?</b></summary>

Making a trained model available to produce predictions for real users, e.g. via
an API, batch job, or embedded in an app.
</details>

<details>
<summary><b>17. What is model/data drift?</b></summary>

When the statistical properties of production data change over time, degrading a
model trained on older data. It's why monitoring is essential.
</details>

<details>
<summary><b>18. Does more data always help?</b></summary>

More *relevant, high-quality* data usually helps. More noisy or duplicated data
may not. Quality and relevance matter as much as quantity.
</details>

<details>
<summary><b>19. Can ML solve any problem?</b></summary>

No. It needs data, a learnable pattern, and tolerance for imperfect answers.
Deterministic, rule-based problems are better solved by explicit code.
</details>

<details>
<summary><b>20. What skills does an ML practitioner need?</b></summary>

Programming (Python), math (linear algebra, calculus, probability), data wrangling,
domain knowledge, and software engineering for production.
</details>

## 11. Further reading

- *"An Introduction to Statistical Learning"* — Chapter 1–2 (see [RESOURCES.md](../../RESOURCES.md)).
- Stanford CS229 lecture notes, "Introduction."
- Continue to [Chapter 02 — Python Review](../chapter-02-python-review/).
