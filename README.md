# MMoE Multi-Objective S&P 500 Sector Portfolio Engine

A **Multi-Task Learning (MTL)** portfolio allocation system built with **PyTorch**. Every Friday close, the model predicts three competing forward objectives across the **11 S&P 500 Select Sector SPDR ETFs**—eliminating survivorship bias—and converts those signals into risk-adjusted weekly portfolio weights.

---

## Architecture & Objectives

Instead of predicting a single price target, the engine uses a **Multi-gate Mixture-of-Experts (MMoE)** network with shared categorical embeddings (`ticker_id`, `month`), **6 parallel Expert MLPs**, and **3 task-specific gating networks**:

| Task | Target Definition ($t \to t+5\text{d}$) | Output & Loss |
| :--- | :--- | :--- |
| **Alpha (Return)** | Forward 5-day excess log return vs. 3M T-Bill | Linear / `HuberLoss(δ=0.05)` |
| **Risk (Volatility)** | Annualized forward 5-day realized volatility | `Softplus` / `MSELoss` |
| **Tail-Risk** | Binary indicator: intra-week max drawdown $\le -3\%$ | Logit / `BCEWithLogitsLoss` |

All **18 input features** are strictly **stationary** (log returns, EMA log distance, rolling volume z-scores, bounded RSI, cross-sectional percentile ranks, VIX z-score/changes, and `10Y-3M` yield spread), scaled strictly on the training split (`2010–2020`).

---

## Out-of-Sample Results (2024–2026)

### 1. Multi-Task Balancing: Fixed Weights vs. Kendall Uncertainty Weighting
Because `BCEWithLogitsLoss` (~0.45) is orders of magnitude larger than weekly return `HuberLoss` (~0.0003), fixed loss weights drowned out the Return task. Implementing **Kendall’s Homoscedastic Uncertainty Weighting** (with clamped log-variances) unlocked cross-sectional ranking power:

| Run | Rank IC (Return) | Vol RMSE | Tail ROC-AUC |
| :--- | :---: | :---: | :---: |
| Fixed Weights `(1.0, 1.0, 0.5)` | `-0.0063` | `0.0995` | **`0.6291`** |
| **Kendall Uncertainty Weighting (V1)** | **`+0.0263`** | **`0.0934`** | `0.5758` |

### 2. Weekly Portfolio Backtest (Net of 5 bps Transaction Fees)
Portfolio weights are assigned via cross-sectional z-scored utility: $u_i = \hat{r}_i - \lambda \hat{\sigma}_i - \gamma \hat{p}_{\text{tail},i}$, passed through a temperature-scaled Softmax (`T = 1.5`, max weight `30%`).

| Strategy (`T = 1.5`, `5 bps` fees) | Cum. Return | Ann. Return | Ann. Vol | Sharpe | Sortino | Max Drawdown | Avg Weekly Turnover |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`mmoe_return_only`** | `+53.75%` | `+15.53%` | `13.05%` | **`1.173`** | **`1.705`** | `-13.92%` | `55.5%` |
| **`mmoe_ret_vol`** | `+51.67%` | `+15.00%` | `12.82%` | `1.156` | `1.676` | `-13.58%` | `57.0%` |
| **`mmoe_full_multi_obj`** | `+51.45%` | `+14.94%` | `12.79%` | `1.155` | `1.676` | **`-13.53%`** | `58.0%` |
| `equal_weight_1_N` | `+47.83%` | `+14.01%` | `12.10%` | `1.146` | `1.648` | `-13.66%` | `0.0%` |
| `SPY_buy_and_hold` | `+61.06%` | `+17.34%` | `15.40%` | `1.117` | `1.676` | `-16.88%` | `0.0%` |

*(At `T = 0.5`, `mmoe_return_only` reached **`1.194` Sharpe** and **`+60.73%` cumulative return**, at the cost of `91.8%` weekly turnover. `T = 1.5` is set as the production default to control trading friction.)*

---

## Quickstart: Reproduce & Serve

### 1. Run the Training Pipeline
```bash
pip install -r requirements.txt
python src/data/ingest.py
python src/data/features.py
python -m src.train
python -m src.backtest.evaluate_portfolio