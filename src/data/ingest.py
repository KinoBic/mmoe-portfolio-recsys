from pathlib import Path
import yaml
import pandas as pd
import yfinance as yf


def load_config(config_path: str = "configs/data_config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def fetch_assets_daily(cfg: dict) -> pd.DataFrame:
    data_cfg = cfg["data"]
    asset_map: dict = data_cfg["assets"]
    tickers = list(asset_map.keys())

    print(f"Downloading {len(tickers)} sector ETFs ({data_cfg['start_date']} -> {data_cfg['end_date']})...")
    raw = yf.download(
        tickers=tickers,
        start=data_cfg["start_date"],
        end=data_cfg["end_date"],
        interval=data_cfg["interval"],
        auto_adjust=data_cfg["auto_adjust"],
        group_by="ticker",
        threads=False,
        progress=False,
    )

    frames = []
    for ticker, sector in asset_map.items():
        if ticker not in raw.columns.get_level_values(0):
            print(f"  [WARN] Missing ticker from response: {ticker}")
            continue

        df_t = raw[ticker].copy()
        df_t = df_t.dropna(subset=["Close"])  # Keep natural inception date (e.g., XLRE 2015, XLC 2018)
        df_t.index.name = "date"
        df_t = df_t.reset_index()

        # Standardize column names to snake_case
        df_t.columns = [c.lower().replace(" ", "_") for c in df_t.columns]
        df_t["ticker"] = ticker
        df_t["sector"] = sector
        frames.append(df_t[["date", "ticker", "sector", "open", "high", "low", "close", "volume"]])

    assets_df = pd.concat(frames, ignore_index=True)
    assets_df["date"] = pd.to_datetime(assets_df["date"]).dt.tz_localize(None)
    assets_df = assets_df.sort_values(["ticker", "date"]).reset_index(drop=True)
    return assets_df


def fetch_macro_daily(cfg: dict) -> pd.DataFrame:
    data_cfg = cfg["data"]
    macro_map: dict = data_cfg["macro_tickers"]
    benchmark = data_cfg["benchmark"]
    all_tickers = [benchmark] + list(macro_map.keys())

    print(f"Downloading benchmark ({benchmark}) and {len(macro_map)} macro series...")
    raw = yf.download(
        tickers=all_tickers,
        start=data_cfg["start_date"],
        end=data_cfg["end_date"],
        interval=data_cfg["interval"],
        auto_adjust=data_cfg["auto_adjust"],
        group_by="ticker",
        progress=False,
    )

    series_dict = {}
    # Benchmark close & volume
    series_dict["spy_close"] = raw[benchmark]["Close"]
    series_dict["spy_volume"] = raw[benchmark]["Volume"]

    # Macro close series
    for ticker, col_name in macro_map.items():
        series_dict[col_name] = raw[ticker]["Close"]

    macro_df = pd.DataFrame(series_dict)
    macro_df.index.name = "date"
    macro_df = macro_df.reset_index()
    macro_df["date"] = pd.to_datetime(macro_df["date"]).dt.tz_localize(None)

    # Bond/VIX calendars occasionally differ by 1-2 holidays; forward-fill strictly past values
    macro_df = macro_df.sort_values("date").ffill().reset_index(drop=True)
    return macro_df


def print_sanity_summary(assets_df: pd.DataFrame, macro_df: pd.DataFrame) -> None:
    print("\n--- Assets Summary ---")
    summary = assets_df.groupby("ticker").agg(
        start_date=("date", "min"),
        end_date=("date", "max"),
        rows=("date", "count"),
        nulls=("close", lambda s: s.isna().sum()),
    )
    print(summary.to_string())

    print("\n--- Macro Summary ---")
    print(f"Rows: {len(macro_df)} | Date range: {macro_df['date'].min().date()} -> {macro_df['date'].max().date()}")
    print("Null counts:\n", macro_df.isna().sum().to_string())


def main() -> None:
    cfg = load_config()
    raw_dir = Path(cfg["data"]["output"]["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)

    assets_df = fetch_assets_daily(cfg)
    macro_df = fetch_macro_daily(cfg)

    assets_path = raw_dir / cfg["data"]["output"]["assets_file"]
    macro_path = raw_dir / cfg["data"]["output"]["macro_file"]

    assets_df.to_parquet(assets_path, index=False)
    macro_df.to_parquet(macro_path, index=False)

    print_sanity_summary(assets_df, macro_df)
    print(f"\nSaved:\n  - {assets_path}\n  - {macro_path}")


if __name__ == "__main__":
    main()