import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, mean_squared_error
from torch.utils.data import DataLoader
import yaml

from src.data.dataset import SectorWeeklyDataset
from src.models.mmoe import MMoEPortfolioNet
from src.models.uncertainty_loss import KendallUncertaintyLoss


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_yaml(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def compute_weekly_rank_ic(dates: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray) -> float:
    df_tmp = pd.DataFrame({"date": dates, "y_true": y_true, "y_pred": y_pred})
    ics = []
    for _, grp in df_tmp.groupby("date"):
        if len(grp) < 4 or grp["y_pred"].std() < 1e-12:
            continue
        ic, _ = spearmanr(grp["y_true"], grp["y_pred"])
        if not np.isnan(ic):
            ics.append(ic)
    return float(np.mean(ics)) if ics else 0.0


@torch.no_grad()
def evaluate(
    model: nn.Module,
    uncertainty_loss: KendallUncertaintyLoss,
    loader: DataLoader,
    dates: np.ndarray,
    criteria: dict,
    device: torch.device,
) -> dict:
    model.eval()
    total_loss = 0.0
    n_samples = 0

    all_y_ret, all_p_ret = [], []
    all_y_vol, all_p_vol = [], []
    all_y_tail, all_p_tail = [], []

    for batch in loader:
        x_num = batch["x_num"].to(device)
        ticker_id = batch["ticker_id"].to(device)
        month = batch["month"].to(device)
        y_ret = batch["y_ret"].to(device)
        y_vol = batch["y_vol"].to(device)
        y_tail = batch["y_tail"].to(device)

        out = model(x_num, ticker_id, month)

        loss_ret = criteria["ret"](out["pred_ret"], y_ret)
        loss_vol = criteria["vol"](out["pred_vol"], y_vol)
        loss_tail = criteria["tail"](out["logit_tail"], y_tail)

        loss, _ = uncertainty_loss(loss_ret, loss_vol, loss_tail)

        bs = x_num.size(0)
        total_loss += loss.item() * bs
        n_samples += bs

        all_y_ret.append(y_ret.cpu().numpy())
        all_p_ret.append(out["pred_ret"].cpu().numpy())
        all_y_vol.append(y_vol.cpu().numpy())
        all_p_vol.append(out["pred_vol"].cpu().numpy())
        all_y_tail.append(y_tail.cpu().numpy())
        all_p_tail.append(torch.sigmoid(out["logit_tail"]).cpu().numpy())

    y_ret_np = np.concatenate(all_y_ret).ravel()
    p_ret_np = np.concatenate(all_p_ret).ravel()
    y_vol_np = np.concatenate(all_y_vol).ravel()
    p_vol_np = np.concatenate(all_p_vol).ravel()
    y_tail_np = np.concatenate(all_y_tail).ravel()
    p_tail_np = np.concatenate(all_p_tail).ravel()

    rank_ic = compute_weekly_rank_ic(dates, y_ret_np, p_ret_np)
    vol_rmse = float(np.sqrt(mean_squared_error(y_vol_np, p_vol_np)))
    tail_auc = float(roc_auc_score(y_tail_np, p_tail_np)) if len(np.unique(y_tail_np)) > 1 else 0.5

    return {
        "loss": total_loss / n_samples,
        "rank_ic": rank_ic,
        "vol_rmse": vol_rmse,
        "tail_auc": tail_auc,
    }


def main() -> None:
    cfg = load_yaml("configs/model_config.yaml")
    set_seed(cfg["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Load processed weekly dataset
    df = pd.read_parquet(cfg["data"]["processed_path"])
    feature_cols = cfg["data"]["feature_cols"]
    target_cols = cfg["data"]["target_cols"]

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    # 2. Build Datasets (fit scaler ONLY on train)
    train_ds = SectorWeeklyDataset(train_df, feature_cols, target_cols, scaler_stats=None)
    scaler_stats = train_ds.scaler_stats
    val_ds = SectorWeeklyDataset(val_df, feature_cols, target_cols, scaler_stats=scaler_stats)
    test_ds = SectorWeeklyDataset(test_df, feature_cols, target_cols, scaler_stats=scaler_stats)

    bs = cfg["training"]["batch_size"]
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False)

    # 3. Initialize MMoE Model
    arch = cfg["architecture"]
    model = MMoEPortfolioNet(
        num_features=len(feature_cols),
        num_tickers=cfg["data"]["num_tickers"],
        num_months=cfg["data"]["num_months"],
        ticker_embed_dim=arch["ticker_embed_dim"],
        month_embed_dim=arch["month_embed_dim"],
        num_experts=arch["num_experts"],
        expert_hidden_dim=arch["expert_hidden_dim"],
        expert_out_dim=arch["expert_out_dim"],
        tower_hidden_dim=arch["tower_hidden_dim"],
        dropout=arch["dropout"],
    ).to(device)

    # 4. Losses, Optimizer & Scheduler
    criteria = {
        "ret": nn.HuberLoss(delta=0.05),
        "vol": nn.MSELoss(),
        "tail": nn.BCEWithLogitsLoss(),
    }
    uncertainty_loss = KendallUncertaintyLoss(init_log_vars=[0.0, 0.0, 0.0]).to(device)

    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(uncertainty_loss.parameters()),
        lr=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    # 5. Artifacts Directory
    artifacts_dir = Path(cfg["training"]["artifacts_dir"])
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = artifacts_dir / "mmoe_best.pt"

    # Save scaler stats for inference / serving
    with open(artifacts_dir / "scaler_stats.json", "w") as f:
        json.dump(
            {
                "feature_cols": feature_cols,
                "mean": scaler_stats["mean"].tolist(),
                "std": scaler_stats["std"].tolist(),
            },
            f,
            indent=2,
        )

    # 6. Training Loop with Early Stopping
    best_val_loss = float("inf")
    patience_counter = 0
    patience = cfg["training"]["early_stopping_patience"]
    epochs = cfg["training"]["epochs"]

    print(f"\nStarting training for up to {epochs} epochs...")
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        n_train = 0

        for batch in train_loader:
            x_num = batch["x_num"].to(device)
            ticker_id = batch["ticker_id"].to(device)
            month = batch["month"].to(device)
            y_ret = batch["y_ret"].to(device)
            y_vol = batch["y_vol"].to(device)
            y_tail = batch["y_tail"].to(device)

            optimizer.zero_grad()
            out = model(x_num, ticker_id, month)

            loss_ret = criteria["ret"](out["pred_ret"], y_ret)
            loss_vol = criteria["vol"](out["pred_vol"], y_vol)
            loss_tail = criteria["tail"](out["logit_tail"], y_tail)

            loss, weight_stats = uncertainty_loss(loss_ret, loss_vol, loss_tail)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            b_sz = x_num.size(0)
            train_loss_sum += loss.item() * b_sz
            n_train += b_sz

        train_loss = train_loss_sum / n_train
        val_metrics = evaluate(model, uncertainty_loss, val_loader, val_df["date"].values, criteria, device)
        scheduler.step(val_metrics["loss"])

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"Train: {train_loss:.4f} | Val: {val_metrics['loss']:.4f} | "
            f"IC: {val_metrics['rank_ic']:+.4f} | Vol RMSE: {val_metrics['vol_rmse']:.4f} | "
            f"AUC: {val_metrics['tail_auc']:.4f} | "
            f"w=[{weight_stats['w_ret']:.2f}, {weight_stats['w_vol']:.2f}, {weight_stats['w_tail']:.2f}]"
        )

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            patience_counter = 0
            torch.save(model.state_dict(), best_model_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping triggered at epoch {epoch}.")
                break

    # 7. Final Out-of-Sample Test Evaluation
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    test_metrics = evaluate(model, uncertainty_loss,test_loader, test_df["date"].values, criteria, device)

    print("\n--- Out-of-Sample Test Metrics (2024-2026) ---")
    print(f"Test Loss: {test_metrics['loss']:.4f}")
    print(f"Rank IC:   {test_metrics['rank_ic']:+.4f}")
    print(f"Vol RMSE:  {test_metrics['vol_rmse']:.4f}")
    print(f"Tail AUC:  {test_metrics['tail_auc']:.4f}")

    with open(artifacts_dir / "metrics.json", "w") as f:
        json.dump({"best_val_loss": best_val_loss, "test_metrics": test_metrics}, f, indent=2)
    print(f"\nSaved best model and metrics to {artifacts_dir}/")


if __name__ == "__main__":
    main()