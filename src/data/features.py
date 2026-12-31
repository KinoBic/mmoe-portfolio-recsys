from pathlib import Path
import numpy as np
import pandas as pd
import yaml


def load_yaml(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def compute_rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1 / window, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1 / window, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return (rsi / 100.0).fillna(0.5)  # Scaled to [0, 1]


def build_asset_features(df_t: pd.DataFrame, feat_cfg: dict, target_cfg: dict) -> pd.DataFrame:
    df = df_t.sort_values("date").copy()

    # Daily log return (foundation for stationary features)
    df["log_ret_1d"] = np.log(df["close"] / df["close"].shift(1))

    # Multi-horizon log returns
    for w in feat_cfg["return_windows"]:
        df[f"log_ret_{w}d"] = np.log(df["close"] / df["close"].shift(w))

    # Rolling realized volatility (annualized)
    for w in feat_cfg["vol_windows"]:
        df[f"vol_{w}d"] = df["log_ret_1d"].rolling(w).std() * np.sqrt(252)

    # Log distance to EMA (stationary trend deviation)
    for w in feat_cfg["ema_windows"]:
        ema = df["close"].ewm(span=w, adjust=False).mean()
        df[f"dist_ema_{w}d"] = np.log(df["close"] / ema)

    # Intraday relative range (stationary volatility proxy)
    df["rel_range"] = np.log(df["high"] / df["low"].replace(0, np.nan))

    # Rolling z-score of log volume (volume shock)
    log_vol = np.log1p(df["volume"])
    vz_w = feat_cfg["volume_z_window"]
    df["vol_zscore"] = (log_vol - log_vol.rolling(vz_w).mean()) / (
        log_vol.rolling(vz_w).std().replace(0, np.nan)
    )

    # Bounded RSI [0, 1]
    df["rsi_14"] = compute_rsi(df["close"], window=feat_cfg["rsi_window"])

    # --- Forward Targets (Strictly shifted t -> t+1 to prevent leakage) ---
    h = target_cfg["forward_days"]
    dd_thresh = target_cfg["tail_drawdown_threshold"]

    # Task A: Forward 5-day log return
    df["target_fwd_ret"] = np.log(df["close"].shift(-h) / df["close"])

    # Task B: Forward 5-day realized volatility (std of the next 5 daily returns)
    fwd_daily_rets = pd.concat([df["log_ret_1d"].shift(-i) for i in range(1, h + 1)], axis=1)
    df["target_fwd_vol"] = fwd_daily_rets.std(axis=1) * np.sqrt(252)

    # Task C: Binary tail-risk (1 if min low over next 5 days drops <= dd_thresh from today's close)
    fwd_lows = pd.concat([df["low"].shift(-i) for i in range(1, h + 1)], axis=1)
    min_fwd_low = fwd_lows.min(axis=1)
    max_fwd_dd = (min_fwd_low / df["close"]) - 1.0
    df["target_tail_risk"] = (max_fwd_dd <= dd_thresh).astype(float)

    # Keep track of whether forward target window is complete
    df["valid_target"] = df["close"].shift(-h).notna()

    return df


def build_macro_features(macro_df: pd.DataFrame) -> pd.DataFrame:
    df = macro_df.sort_values("date").copy()

    # SPY stationary returns
    df["spy_ret_5d"] = np.log(df["spy_close"] / df["spy_close"].shift(5))
    df["spy_ret_21d"] = np.log(df["spy_close"] / df["spy_close"].shift(21))

    # VIX stationary transforms (log change + rolling z-score)
    df["vix_chg_5d"] = np.log(df["vix"] / df["vix"].shift(5))
    df["vix_z_63d"] = (df["vix"] - df["vix"].rolling(63).mean()) / (
        df["vix"].rolling(63).std().replace(0, np.nan)
    )

    # Yield curve spread (10Y - 3M) & 5d change in 10Y yield
    df["yield_curve_spread"] = df["us10y_yield"] - df["us3m_yield"]
    df["us10y_chg_5d"] = df["us10y_yield"].diff(5)

    # Risk-free rate (daily decimal proxy for excess return calculation)
    df["rf_weekly"] = (df["us3m_yield"] / 100.0) / 52.0

    keep_cols = [
        "date",
        "spy_ret_5d",
        "spy_ret_21d",
        "vix_chg_5d",
        "vix_z_63d",
        "yield_curve_spread",
        "us10y_chg_5d",
        "rf_weekly",
    ]
    return df[keep_cols]


def main() -> None:
    data_cfg = load_yaml("configs/data_config.yaml")
    feat_cfg = load_yaml("configs/feature_config.yaml")

    raw_dir = Path(data_cfg["data"]["output"]["raw_dir"])
    assets_df = pd.read_parquet(raw_dir / data_cfg["data"]["output"]["assets_file"])
    macro_df = pd.read_parquet(raw_dir / data_cfg["data"]["output"]["macro_file"])

    # 1. Build daily stationary features per ticker
    processed_list = []
    for ticker, grp in assets_df.groupby("ticker"):
        processed_list.append(build_asset_features(grp, feat_cfg["features"], feat_cfg["targets"]))
    daily_df = pd.concat(processed_list, ignore_index=True)

    # 2. Merge stationary macro features
    macro_feats = build_macro_features(macro_df)
    daily_df = daily_df.merge(macro_feats, on="date", how="left")

    # 3. Convert Task A to EXCESS return (subtract risk-free proxy)
    daily_df["target_excess_ret"] = daily_df["target_fwd_ret"] - daily_df["rf_weekly"]

    # 4. Sample strictly on the last trading day of each week (Friday close, or Thursday on holidays)
    daily_df["year_week"] = daily_df["date"].dt.isocalendar().year.astype(str) + "-" + daily_df["date"].dt.isocalendar().week.astype(str).str.zfill(2)
    weekly_dates = daily_df.groupby("year_week")["date"].max().values
    weekly_df = daily_df[daily_df["date"].isin(weekly_dates)].copy()

    # 5. Cross-sectional percentile ranks within each week (across available sectors)
    weekly_df["cs_rank_ret_21d"] = weekly_df.groupby("date")["log_ret_21d"].rank(pct=True)
    weekly_df["cs_rank_vol_21d"] = weekly_df.groupby("date")["vol_21d"].rank(pct=True)

    # 6. Categorical IDs for PyTorch Shared Embeddings
    ticker_list = sorted(data_cfg["data"]["assets"].keys())
    ticker_to_id = {t: i for i, t in enumerate(ticker_list)}
    weekly_df["ticker_id"] = weekly_df["ticker"].map(ticker_to_id)
    weekly_df["month"] = weekly_df["date"].dt.month - 1  # 0..11

    # 7. Clean rows with warm-up NaNs or incomplete forward target windows
    feature_cols = [
        "log_ret_5d", "log_ret_21d", "log_ret_63d",
        "vol_5d", "vol_21d",
        "dist_ema_21d", "dist_ema_63d",
        "rel_range", "vol_zscore", "rsi_14",
        "cs_rank_ret_21d", "cs_rank_vol_21d",
        "spy_ret_5d", "spy_ret_21d",
        "vix_chg_5d", "vix_z_63d",
        "yield_curve_spread", "us10y_chg_5d",
    ]
    target_cols = ["target_excess_ret", "target_fwd_vol", "target_tail_risk"]

    weekly_df = weekly_df[weekly_df["valid_target"]].dropna(subset=feature_cols + target_cols).copy()
    weekly_df = weekly_df.sort_values(["date", "ticker_id"]).reset_index(drop=True)

    # 8. Assign chronological split labels
    train_end = pd.to_datetime(feat_cfg["split"]["train_end"])
    val_end = pd.to_datetime(feat_cfg["split"]["val_end"])
    weekly_df["split"] = np.where(
        weekly_df["date"] <= train_end,
        "train",
        np.where(weekly_df["date"] <= val_end, "val", "test"),
    )

    # Save processed dataset
    out_dir = Path(feat_cfg["output"]["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / feat_cfg["output"]["weekly_file"]
    weekly_df.to_parquet(out_path, index=False)

    print(f"Saved weekly dataset: {out_path}")
    print(f"Shape: {weekly_df.shape}")
    print("\nSplit distribution:")
    print(weekly_df["split"].value_counts().to_string())
    print(f"\nTail-risk positive rate (train): {weekly_df.loc[weekly_df['split']=='train', 'target_tail_risk'].mean():.2%}")


if __name__ == "__main__":
    main()