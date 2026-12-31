import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class SectorWeeklyDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        feature_cols: list[str],
        target_cols: list[str],
        scaler_stats: dict | None = None,
    ):
        self.feature_cols = feature_cols
        self.target_cols = target_cols

        x_num = df[feature_cols].values.astype(np.float32)

        # Fit scaler strictly on train; reuse for val/test
        if scaler_stats is None:
            mean = x_num.mean(axis=0)
            std = x_num.std(axis=0)
            std = np.where(std < 1e-8, 1.0, std)
            self.scaler_stats = {"mean": mean, "std": std}
        else:
            self.scaler_stats = scaler_stats

        x_num = (x_num - self.scaler_stats["mean"]) / self.scaler_stats["std"]
        # Clip extreme outliers (>5 sigma) for stable neural net gradients
        x_num = np.clip(x_num, -5.0, 5.0)

        self.x_num = torch.tensor(x_num, dtype=torch.float32)
        self.ticker_id = torch.tensor(df["ticker_id"].values, dtype=torch.long)
        self.month = torch.tensor(df["month"].values, dtype=torch.long)

        self.y_ret = torch.tensor(df[target_cols[0]].values, dtype=torch.float32).unsqueeze(1)
        self.y_vol = torch.tensor(df[target_cols[1]].values, dtype=torch.float32).unsqueeze(1)
        self.y_tail = torch.tensor(df[target_cols[2]].values, dtype=torch.float32).unsqueeze(1)

    def __len__(self) -> int:
        return len(self.x_num)

    def __getitem__(self, idx: int) -> dict:
        return {
            "x_num": self.x_num[idx],
            "ticker_id": self.ticker_id[idx],
            "month": self.month[idx],
            "y_ret": self.y_ret[idx],
            "y_vol": self.y_vol[idx],
            "y_tail": self.y_tail[idx],
        }