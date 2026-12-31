import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from src.data.dataset import SectorWeeklyDataset
from src.models.mmoe import MMoEPortfolioNet


def load_yaml(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def softmax_weights(scores: np.ndarray, temperature: float = 0.5, max_weight: float = 0.30) -> np.ndarray:
    scaled = (scores - np.max(scores)) / max(temperature, 1e-6)
    w = np.exp(scaled)
    w = w / np.sum(w)

    # Iterative cap to prevent extreme single-sector concentration
    for _ in range(10):
        over = w > max_weight
        if not np.any(over):
            break
        excess = np.sum(w[over] - max_weight)
        w[over] = max_weight
        under = ~over
        if np.any(under):
            w[under] += excess * (w[under] / np.sum(w[under]))
    return w / np.sum(w)


def compute_metrics(weekly_rets: pd.Series, turnovers: pd.Series | None = None) -> dict:
    r = weekly_rets.dropna().values
    ann_factor = 52.0

    cum = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(cum)
    drawdown = (cum / peak) - 1.0
    max_dd = float(np.min(drawdown))

    ann_ret = float(cum[-1] ** (ann_factor / len(r)) - 1.0)
    ann_vol = float(np.std(r, ddof=1) * np.sqrt(ann_factor))
    sharpe = float((np.mean(r) / (np.std(r, ddof=1) + 1e-12)) * np.sqrt(ann_factor))

    downside = np.minimum(r, 0.0)
    downside_std = np.sqrt(np.mean(downside ** 2)) + 1e-12
    sortino = float((np.mean(r) / downside_std) * np.sqrt(ann_factor))

    return {
        "Cumulative Return": f"{(cum[-1] - 1.0) * 100:+.2f}%",
        "Ann. Return": f"{ann_ret * 100:+.2f}%",
        "Ann. Vol": f"{ann_vol * 100:.2f}%",
        "Sharpe": round(sharpe, 3),
        "Sortino": round(sortino, 3),
        "Max Drawdown": f"{max_dd * 100:.2f}%",
        "Avg Weekly Turnover": f"{turnovers.mean() * 100:.1f}%" if turnovers is not None else "0.0%",
    }


@torch.no_grad()
def predict_test_set(model_cfg: dict, bt_cfg: dict) -> pd.DataFrame:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    artifacts_dir = Path(model_cfg["training"]["artifacts_dir"])

    # Load scaler stats fitted strictly on train
    with open(artifacts_dir / "scaler_stats.json", "r") as f:
        scaler_json = json.load(f)
    scaler_stats = {
        "mean": np.array(scaler_json["mean"], dtype=np.float32),
        "std": np.array(scaler_json["std"], dtype=np.float32),
    }

    df = pd.read_parquet(model_cfg["data"]["processed_path"])
    split_df = df[df["split"] == bt_cfg["backtest"]["split"]].copy().reset_index(drop=True)

    ds = SectorWeeklyDataset(
        split_df,
        model_cfg["data"]["feature_cols"],
        model_cfg["data"]["target_cols"],
        scaler_stats=scaler_stats,
    )

    arch = model_cfg["architecture"]
    model = MMoEPortfolioNet(
        num_features=len(model_cfg["data"]["feature_cols"]),
        num_tickers=model_cfg["data"]["num_tickers"],
        num_months=model_cfg["data"]["num_months"],
        ticker_embed_dim=arch["ticker_embed_dim"],
        month_embed_dim=arch["month_embed_dim"],
        num_experts=arch["num_experts"],
        expert_hidden_dim=arch["expert_hidden_dim"],
        expert_out_dim=arch["expert_out_dim"],
        tower_hidden_dim=arch["tower_hidden_dim"],
        dropout=arch["dropout"],
    ).to(device)
    model.load_state_dict(torch.load(artifacts_dir / "mmoe_best.pt", map_location=device))
    model.eval()

    out = model(ds.x_num.to(device), ds.ticker_id.to(device), ds.month.to(device))
    split_df["pred_ret"] = out["pred_ret"].cpu().numpy().ravel()
    split_df["pred_vol"] = out["pred_vol"].cpu().numpy().ravel()
    split_df["p_tail"] = torch.sigmoid(out["logit_tail"]).cpu().numpy().ravel()

    # Convert log forward return back to simple return for exact portfolio compounding
    split_df["actual_simple_ret"] = np.exp(split_df["target_fwd_ret"]) - 1.0
    return split_df


def run_strategy_backtest(
    preds_df: pd.DataFrame,
    lambda_vol: float,
    gamma_tail: float,
    temperature: float,
    max_weight: float,
    tc_bps: float,
) -> tuple[pd.Series, pd.Series]:
    tc_rate = tc_bps / 10_000.0
    prev_w = None
    weekly_rets = {}
    weekly_turnovers = {}

    for dt, grp in preds_df.groupby("date", sort=True):
        grp = grp.sort_values("ticker_id")
        r_pred = grp["pred_ret"].values
        v_pred = grp["pred_vol"].values
        t_pred = grp["p_tail"].values

        # Cross-sectional z-score each Friday so penalty weights are scale-consistent
        def zscore(x):
            return (x - x.mean()) / (x.std() + 1e-8)

        utility = zscore(r_pred) - lambda_vol * zscore(v_pred) - gamma_tail * zscore(t_pred)
        w = softmax_weights(utility, temperature=temperature, max_weight=max_weight)

        if prev_w is None:
            turnover = 0.0  # Exclude initial funding from ongoing rebalancing turnover
        else:
            turnover = float(np.sum(np.abs(w - prev_w)))

        gross_ret = float(np.sum(w * grp["actual_simple_ret"].values))
        net_ret = gross_ret - (turnover * tc_rate)

        weekly_rets[dt] = net_ret
        weekly_turnovers[dt] = turnover
        prev_w = w

    return pd.Series(weekly_rets, name="ret"), pd.Series(weekly_turnovers, name="turnover")


def get_spy_weekly_returns(macro_path: str, dates: pd.Index) -> pd.Series:
    macro_df = pd.read_parquet(macro_path).sort_values("date").set_index("date")
    spy_weekly = macro_df["spy_close"].reindex(dates).ffill().pct_change().shift(-1)
    return spy_weekly.fillna(0.0)


def main() -> None:
    model_cfg = load_yaml("configs/model_config.yaml")
    bt_cfg = load_yaml("configs/backtest_config.yaml")
    b = bt_cfg["backtest"]

    preds_df = predict_test_set(model_cfg, bt_cfg)
    results = {}
    equity_curves = {}

    # 1. Run MMoE ablation strategies
    for name, params in b["strategies"].items():
        rets, turns = run_strategy_backtest(
            preds_df,
            lambda_vol=params["lambda_vol"],
            gamma_tail=params["gamma_tail"],
            temperature=b["temperature"],
            max_weight=b["max_weight"],
            tc_bps=b["transaction_cost_bps"],
        )
        results[name] = compute_metrics(rets, turns)
        equity_curves[name] = (1.0 + rets).cumprod()

    # 2. Benchmark: Equal-Weight (1/N) across the 11 Sector ETFs
    ew_rets = preds_df.groupby("date")["actual_simple_ret"].mean().sort_index()
    results["equal_weight_1_N"] = compute_metrics(ew_rets, None)
    equity_curves["equal_weight_1_N"] = (1.0 + ew_rets).cumprod()

    # 3. Benchmark: Buy-and-Hold SPY
    spy_rets = get_spy_weekly_returns(b["macro_raw_path"], ew_rets.index)
    results["SPY_buy_and_hold"] = compute_metrics(spy_rets, None)
    equity_curves["SPY_buy_and_hold"] = (1.0 + spy_rets).cumprod()

    summary_df = pd.DataFrame(results).T
    print("\n=== Out-of-Sample Weekly Backtest (2024-2026, Net of 5 bps Fees) ===")
    print(summary_df.to_string())

    # Save artifacts
    out_dir = Path(b["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(out_dir / "backtest_summary.csv")
    pd.DataFrame(equity_curves).to_csv(out_dir / "equity_curves.csv")
    print(f"\nSaved backtest summary and equity curves to {out_dir}/")


if __name__ == "__main__":
    main()