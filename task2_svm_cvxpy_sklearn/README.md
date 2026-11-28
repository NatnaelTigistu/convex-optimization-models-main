# Task 2: Soft-Margin SVM — CVXPY vs scikit-learn

Solves the primal soft-margin SVM as a convex quadratic program (QP) using
CVXPY, and benchmarks the resulting model directly against scikit-learn's
`SVC(kernel="linear")` on the same synthetic dataset.

## What it does

1. **Dataset** — generates a 2D binary classification dataset with
   intentional class overlap (`sklearn.datasets.make_classification`),
   labels mapped to `{-1, +1}`.
2. **CVXPY QP** — formulates and solves the primal soft-margin SVM:

   ```
   minimize   0.5 * ||w||^2 + C * sum(xi)
   subject to y_i * (w^T x_i + b) >= 1 - xi_i
              xi_i >= 0
   ```

3. **sklearn benchmark** — fits a linear `SVC` with the same `C` on the same
   data as an independent check.
4. **Comparison** — compares learned `w`, `b`, training accuracy, and
   margin-violation / support-vector counts between the two solutions.
5. **Decision boundary plots** — visualizes both models' decision
   boundaries and margins side by side.
6. **Hyperparameter sweep** — solves the QP across
   `C = [0.001, 0.01, 0.1, 1, 10, 100]`, and plots margin width /
   violations vs. `C`.

## How to run

```bash
pip install -r requirements.txt
jupyter notebook svm_cvxpy_vs_sklearn.ipynb
```

Run all cells — plots render inline.

## Key result

At `C = 1.0`, CVXPY and sklearn agree closely: learned weights match to
~4 decimal places (`w` ratio ≈ [0.9996, 1.0000]), `b` matches to 3 decimal
places, and both report 83% training accuracy.

## Files

- `svm_cvxpy_vs_sklearn.ipynb` — full notebook
- `requirements.txt` — Python dependencies
- `README.md` — this file
