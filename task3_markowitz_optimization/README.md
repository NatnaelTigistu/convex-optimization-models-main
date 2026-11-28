# Task 3: Markowitz Mean-Variance Portfolio Optimization via CVXPY

Builds a Markowitz mean-variance portfolio optimization model in CVXPY
using real historical asset data, with an exact budget allocation
(weights sum to 1) and long-only (no short-selling) constraint.

## What it does

1. **Real asset data** — pulls 5 years of daily closing prices for 5
   assets across different sectors (`AAPL`, `MSFT` — tech; `JNJ` —
   healthcare; `JPM` — financials; `XOM` — energy) via `yfinance`.
2. **Expected returns & covariance** — converts daily prices to daily
   returns, then annualizes into the expected returns vector (`mu`) and
   covariance matrix (`Sigma`, ~252 trading days/year).
3. **Validation** — confirms `Sigma` is symmetric and positive
   semi-definite (checks smallest eigenvalue), which is required for the
   QP to be well-posed.
4. **CVXPY QP** — formulates and solves:

   ```
   minimize   w^T Sigma w
   subject to mu^T w >= target_return
              sum(w) == 1
              w >= 0
   ```

   Solver execution status, optimal portfolio variance/volatility, and
   optimal allocation weights are printed and verified.
5. **Efficient frontier** — re-solves the optimization across a sweep of
   target returns (from the lowest- to highest-return individual asset)
   to trace the minimum achievable risk at each return level.
6. **Frontier plot** — visualizes risk (volatility) vs. return along the
   frontier, with individual assets plotted for reference.
7. **Allocation shift table** — shows how portfolio weights across the 5
   assets shift as target return (and risk) increases along the frontier.

## How to run

```bash
pip install -r requirements.txt
jupyter notebook markowitz_portfolio_optimization.ipynb
```

Run all cells — plots render inline. Note: Step 1 requires an internet
connection to pull live price data via `yfinance`; results will vary
slightly depending on the date range at the time of execution.

## Files

- `markowitz_portfolio_optimization.ipynb` — full notebook
- `requirements.txt` — Python dependencies
- `README.md` — this file
