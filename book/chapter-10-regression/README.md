# Chapter 10 — Regression

> Regression predicts a **continuous number** — a price, a temperature, a score —
> by fitting a function to data. Linear regression is the "hello world" of machine
> learning, and the ideas here (loss functions, gradient descent, regularization)
> power almost everything that follows.

**Prerequisites:** [Chapter 03 — Linear Algebra](../chapter-03-linear-algebra/),
[Chapter 04 — Statistics](../chapter-04-statistics/), basic NumPy.
**You will be able to:**
- Derive and explain linear regression from first principles.
- Solve it two ways: the closed-form **normal equation** and **gradient descent**.
- Implement it from scratch, matching scikit-learn.
- Diagnose and fix underfitting, overfitting, and multicollinearity.
- Apply regularization (Ridge, Lasso) and know when to use each.

Companion code: [`src/mlmastery/linear_regression.py`](../../src/mlmastery/linear_regression.py)
· Notebook: [`notebooks/10_linear_regression.ipynb`](../../notebooks/10_linear_regression.ipynb)

---

## 1. Theory

Suppose you want to predict a house's **price** from its **size**. You plot your
data and notice the points roughly follow a straight line: bigger houses cost
more. Linear regression finds the *best* straight line through those points.

With one feature, the model is the equation of a line:

$$
\hat{y} = w \cdot x + b
$$

- $\hat{y}$ (read "y-hat") is the **prediction**.
- $w$ is the **weight** (slope): how much price changes per unit of size.
- $b$ is the **bias** (intercept): the predicted price when size is 0.

With many features (size, bedrooms, age…), it becomes a weighted sum:

$$
\hat{y} = w_1 x_1 + w_2 x_2 + \dots + w_n x_n + b
$$

**Learning** means choosing the weights $w$ and bias $b$ that make the line fit
the data as closely as possible. "Closely" needs a precise meaning — that's the
loss function.

## 2. Mathematics

### The cost function (Mean Squared Error)

We measure error as the average squared distance between predictions and truth:

$$
J(w, b) = \frac{1}{m} \sum_{i=1}^{m} \left( \hat{y}^{(i)} - y^{(i)} \right)^2
$$

- $m$ is the number of training examples.
- $\hat{y}^{(i)} - y^{(i)}$ is the **residual**: how far off prediction $i$ is.
- We **square** it so positive and negative errors don't cancel, and so large
  errors are penalized more heavily.

Our goal: find $w, b$ that **minimize** $J$. There are two ways.

### Method A — The normal equation (closed form)

If we fold the bias into the weights (by adding a column of ones to $X$), the
minimizing weights have an exact formula from calculus:

$$
w = (X^\top X)^{-1} X^\top y
$$

**Where does this come from?** Set the gradient of $J$ to zero and solve for $w$.
No iteration needed — one linear-algebra computation gives the exact answer.

> **Stability tip:** $X^\top X$ can be non-invertible (e.g. duplicated features).
> In code we use the **pseudo-inverse** `np.linalg.pinv`, which handles this
> gracefully. That's exactly what our from-scratch class does.

### Method B — Gradient descent (iterative)

For huge datasets, inverting a matrix is too expensive. Instead we start with a
guess and repeatedly step "downhill" on the cost surface. The gradient (direction
of steepest increase) of the MSE with respect to the weights is:

$$
\frac{\partial J}{\partial w} = \frac{2}{m} X^\top (Xw - y)
$$

We move in the **opposite** direction (downhill), scaled by a **learning rate** $\alpha$:

$$
w := w - \alpha \cdot \frac{\partial J}{\partial w}
$$

Repeat until the cost stops decreasing. The learning rate matters:

- **Too large:** you overshoot the minimum and diverge.
- **Too small:** you converge painfully slowly.

## 3. Visual explanation

```mermaid
graph LR
    A[Start: random weights] --> B[Compute predictions]
    B --> C[Compute cost J]
    C --> D[Compute gradient]
    D --> E[Step downhill:<br/>w := w - α·gradient]
    E --> F{Cost stopped<br/>decreasing?}
    F -- No --> B
    F -- Yes --> G[Done: fitted line]
```

Picture the cost $J$ as a valley. Gradient descent is a ball rolling to the
bottom. Each step, it feels which way is downhill (the negative gradient) and
takes a step of size $\alpha$. The notebook plots the `cost_history_` so you can
*see* it descend.

## 4. Python implementation (minimal)

The whole idea in a few lines of NumPy — the normal equation:

```python
import numpy as np

def fit_linear_regression(X, y):
    # Add a column of ones so the intercept is learned like any weight.
    X_b = np.hstack([np.ones((X.shape[0], 1)), X])   # shape (m, n+1)
    # Closed-form solution using the stable pseudo-inverse.
    theta = np.linalg.pinv(X_b) @ y                  # theta[0] = bias, rest = weights
    return theta

# Example: y = 2x + 1
X = np.array([[1.0], [2.0], [3.0]])
y = np.array([3.0, 5.0, 7.0])
theta = fit_linear_regression(X, y)
print(theta)   # -> [1. 2.]  (bias=1, weight=2)  ✔
```

## 5. Scikit-learn implementation

```python
from sklearn.linear_model import LinearRegression

model = LinearRegression()      # normal-equation solver under the hood
model.fit(X, y)
print(model.intercept_, model.coef_)   # -> 1.0 [2.0]
print(model.predict([[4.0]]))          # -> [9.0]
```

Same answer, one line. In production you use this. But now you know what it does.

## 6. From-scratch implementation

Our reference implementation lives in
[`src/mlmastery/linear_regression.py`](../../src/mlmastery/linear_regression.py).
It supports **both** solvers and tracks the cost history for gradient descent:

```python
from mlmastery import LinearRegression, r2_score

# Closed form
model = LinearRegression(method="normal_equation").fit(X, y)

# Or watch gradient descent converge
gd = LinearRegression(method="gradient_descent", learning_rate=0.1, n_iterations=1000)
gd.fit(X, y)
print(gd.cost_history_[-1])   # final cost, lower than the first
```

The test suite ([`tests/test_linear_regression.py`](../../tests/test_linear_regression.py))
proves our version matches scikit-learn's coefficients to within `1e-8`.

## 7. Real-world example — California Housing

```python
from sklearn.datasets import fetch_california_housing
from mlmastery import (
    LinearRegression,
    StandardScaler,
    train_test_split,
    root_mean_squared_error,
)

data = fetch_california_housing()
X, y = data.data, data.target                       # predict median house value

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=0)
scaler = StandardScaler().fit(X_tr)                 # fit on TRAIN only (no leakage)
model = LinearRegression().fit(scaler.transform(X_tr), y_tr)

preds = model.predict(scaler.transform(X_te))
print("RMSE:", round(root_mean_squared_error(y_te, preds), 3))
```

> **Note:** always standardize features **before** gradient descent, and always
> fit the scaler on the training set only. The notebook walks through this fully.

## 8. Best practices

- **Standardize features** before gradient descent so all weights update at
  comparable rates.
- **Fit the scaler on training data only**, then apply to test data — otherwise
  you leak information.
- **Check residuals.** They should look like random noise. Patterns (a curve, a
  funnel shape) signal a wrong model or missing features.
- **Prefer the normal equation** for small/medium data (< ~10k features), and
  gradient descent for large-scale or streaming data.
- **Add regularization** when you have many features or multicollinearity.

## 9. Common mistakes

- **Forgetting to scale** → gradient descent crawls or diverges.
- **Data leakage** → fitting the scaler (or selecting features) using the test set.
- **Extrapolating** → linear models are unreliable far outside the training range.
- **Assuming linearity** → if the true relationship curves, use polynomial
  features or a non-linear model.
- **Ignoring multicollinearity** → highly correlated features make individual
  weights unstable and hard to interpret (Ridge helps).

## 10. Performance discussion

| | Normal equation | Gradient descent |
|---|---|---|
| **Time** | $O(n^3)$ in features (matrix inversion) | $O(k \cdot m \cdot n)$ for $k$ iterations |
| **Best when** | Few features, exact answer wanted | Many features/rows, streaming data |
| **Learning rate?** | Not needed | Must be tuned |
| **Memory** | Needs $X^\top X$ in memory | Works in mini-batches |

**Regularization** modifies the cost to shrink weights:

- **Ridge (L2):** adds $\lambda \sum w_j^2$. Shrinks weights smoothly; great for
  multicollinearity. Keeps all features.
- **Lasso (L1):** adds $\lambda \sum |w_j|$. Drives some weights to *exactly zero*,
  performing automatic feature selection.
- **Elastic Net:** a mix of both.

Here $\lambda$ controls strength: larger $\lambda$ = simpler model = more bias,
less variance (see [Chapter 15](../chapter-15-model-evaluation/) on bias–variance).

## 11. Exercises

1. Derive $w = (X^\top X)^{-1} X^\top y$ by setting $\partial J / \partial w = 0$.
2. Implement gradient descent from scratch (no libraries) for one feature and plot
   the cost per iteration. Confirm it decreases.
3. On the California Housing data, compare normal-equation vs gradient-descent
   coefficients. Are they the same? Why (approximately)?
4. Add a polynomial feature ($x^2$) and show it fits a curved relationship better.
5. Train Ridge with several $\lambda$ values; plot how the coefficients shrink.
6. Introduce a duplicated feature and observe what happens to the weights with and
   without Ridge.

## 12. Mini project — Predict house prices end to end

Using the California Housing dataset: (1) explore and visualize, (2) split and
scale correctly, (3) train linear + Ridge + Lasso, (4) compare RMSE and R² on the
test set, (5) plot residuals, (6) write a short paragraph on which model you'd
ship and why. Aim for a clean, reproducible notebook. This mirrors a real
data-science take-home.

## 13. Interview questions

<details><summary><b>1. What assumptions does linear regression make?</b></summary>
Linearity, independence of errors, homoscedasticity (constant error variance),
normally distributed errors, and little multicollinearity.
</details>

<details><summary><b>2. Why square the errors in MSE?</b></summary>
Squaring prevents positive and negative errors from canceling, penalizes large
errors more, and yields a smooth, differentiable, convex cost with a clean
closed-form minimum.
</details>

<details><summary><b>3. Normal equation vs gradient descent — when to use each?</b></summary>
Normal equation for small/medium feature counts (exact, no tuning). Gradient
descent for large-scale or streaming data where inverting $X^\top X$ is too costly.
</details>

<details><summary><b>4. What does the learning rate control, and what if it's wrong?</b></summary>
The step size in gradient descent. Too large → overshoot/diverge; too small →
slow convergence.
</details>

<details><summary><b>5. What is multicollinearity and why is it a problem?</b></summary>
When features are highly correlated. It makes $X^\top X$ near-singular, so weight
estimates become unstable and hard to interpret. Ridge regression mitigates it.
</details>

<details><summary><b>6. Ridge vs Lasso?</b></summary>
Both add a penalty on weight size. Ridge (L2) shrinks weights smoothly and keeps
all features; Lasso (L1) can zero out weights, doing feature selection.
</details>

<details><summary><b>7. Why use the pseudo-inverse instead of the inverse?</b></summary>
The pseudo-inverse gives a valid least-squares solution even when $X^\top X$ is
singular or ill-conditioned, so the solver stays numerically stable.
</details>

<details><summary><b>8. What is R² and what does R²=0 mean?</b></summary>
The fraction of variance in $y$ explained by the model. R²=1 is perfect; R²=0
means the model does no better than predicting the mean; negative means worse.
</details>

<details><summary><b>9. Why standardize features before gradient descent?</b></summary>
So features share a comparable scale; otherwise large-scale features dominate the
gradient and convergence is slow or unstable.
</details>

<details><summary><b>10. How do you handle a non-linear relationship with a linear model?</b></summary>
Engineer non-linear features (polynomials, interactions, logs) so the model is
linear in parameters but non-linear in the original inputs.
</details>

<details><summary><b>11. What is the bias term and what does it represent?</b></summary>
The intercept — the predicted value when all features are zero. It lets the line
not pass through the origin.
</details>

<details><summary><b>12. Is MSE convex for linear regression? Why does that matter?</b></summary>
Yes. Convexity means there's a single global minimum, so gradient descent won't
get stuck in a bad local minimum.
</details>

<details><summary><b>13. How do you detect overfitting in regression?</b></summary>
Training error much lower than validation/test error. Fix with more data,
regularization, or fewer features.
</details>

<details><summary><b>14. What are residuals and how do you use them?</b></summary>
The differences between predictions and actuals. Plotting them checks assumptions:
random scatter is good; patterns indicate a mis-specified model.
</details>

<details><summary><b>15. Explain the bias–variance trade-off for regression.</b></summary>
Simple models (high bias) underfit; complex models (high variance) overfit.
Regularization trades a little bias for a large drop in variance.
</details>

<details><summary><b>16. What is polynomial regression?</b></summary>
Linear regression on polynomial features of the inputs. Still linear in the
weights, so the same math applies.
</details>

<details><summary><b>17. How does gradient descent know when to stop?</b></summary>
When the cost change between iterations falls below a tolerance, gradient norm is
tiny, or a max-iteration cap is reached.
</details>

<details><summary><b>18. Why can't we just minimize absolute error instead of squared error?</b></summary>
You can (that's MAE / robust regression), but absolute error isn't differentiable
at zero and lacks a clean closed form; MSE is smoother and convex.
</details>

<details><summary><b>19. What happens to Lasso as λ → ∞?</b></summary>
More weights are driven to exactly zero until, in the limit, all are zero and the
model predicts a constant (the intercept).
</details>

<details><summary><b>20. When would linear regression be a poor choice?</b></summary>
When relationships are strongly non-linear, data has heavy outliers, or features
interact in complex ways better captured by trees or neural networks.
</details>

## 14. Further reading

- ISLP, Chapter 3 (*Linear Regression*) — see [RESOURCES.md](../../RESOURCES.md).
- Stanford CS229 notes, "Linear Regression and Gradient Descent."
- scikit-learn User Guide: *Linear Models*.
- Next: [Chapter 11 — Classification](../chapter-11-classification/).
