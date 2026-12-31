from contextlib import asynccontextmanager
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.models.mmoe import MMoEPortfolioNet


# --- Request / Response Schemas ---
class SectorFeatureInput(BaseModel):
    ticker: str
    ticker_id: int = Field(..., ge=0, le=10)
    month: int = Field(..., ge=0, le=11)
    features: list[float]  # Exact 18 stationary features in config order


class PortfolioRequest(BaseModel):
    assets: list[SectorFeatureInput]
    lambda_vol: float = 0.15
    gamma_tail: float = 0.05
    temperature: float = 1.5
    max_weight: float = 0.30


class AssetRecommendation(BaseModel):
    ticker: str
    weight: float
    pred_ret: float
    pred_vol: float
    p_tail: float


class PortfolioResponse(BaseModel):
    recommendations: list[AssetRecommendation]


# --- Helper Functions ---
def softmax_weights(scores: np.ndarray, temperature: float, max_weight: float) -> np.ndarray:
    scaled = (scores - np.max(scores)) / max(temperature, 1e-6)
    w = np.exp(scaled)
    w = w / np.sum(w)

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


def zscore(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / (x.std() + 1e-8)


# --- App State & Startup Loader ---
state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg_path = Path("configs/model_config.yaml")
    artifacts_dir = Path("artifacts")

    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)

    with open(artifacts_dir / "scaler_stats.json", "r") as f:
        scaler = json.load(f)

    arch = cfg["architecture"]
    model = MMoEPortfolioNet(
        num_features=len(cfg["data"]["feature_cols"]),
        num_tickers=cfg["data"]["num_tickers"],
        num_months=cfg["data"]["num_months"],
        ticker_embed_dim=arch["ticker_embed_dim"],
        month_embed_dim=arch["month_embed_dim"],
        num_experts=arch["num_experts"],
        expert_hidden_dim=arch["expert_hidden_dim"],
        expert_out_dim=arch["expert_out_dim"],
        tower_hidden_dim=arch["tower_hidden_dim"],
        dropout=arch["dropout"],
    )
    model.load_state_dict(torch.load(artifacts_dir / "mmoe_best.pt", map_location="cpu"))
    model.eval()

    state["model"] = model
    state["mean"] = np.array(scaler["mean"], dtype=np.float32)
    state["std"] = np.array(scaler["std"], dtype=np.float32)
    state["num_features"] = len(scaler["feature_cols"])
    yield
    state.clear()


app = FastAPI(
    title="MMoE S&P 500 Sector Portfolio API",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health_check():
    return {"status": "ok", "model_loaded": "model" in state}


@app.post("/predict", response_model=PortfolioResponse)
def predict_allocation(req: PortfolioRequest):
    if not req.assets:
        raise HTTPException(status_code=400, detail="Asset list cannot be empty.")

    expected_dim = state["num_features"]
    for a in req.assets:
        if len(a.features) != expected_dim:
            raise HTTPException(
                status_code=400,
                detail=f"{a.ticker}: expected {expected_dim} features, got {len(a.features)}",
            )

    # Preprocess identically to training
    x_raw = np.array([a.features for a in req.assets], dtype=np.float32)
    x_scaled = (x_raw - state["mean"]) / state["std"]
    x_scaled = np.clip(x_scaled, -5.0, 5.0)

    x_tensor = torch.tensor(x_scaled, dtype=torch.float32)
    ticker_tensor = torch.tensor([a.ticker_id for a in req.assets], dtype=torch.long)
    month_tensor = torch.tensor([a.month for a in req.assets], dtype=torch.long)

    with torch.no_grad():
        out = state["model"](x_tensor, ticker_tensor, month_tensor)
        r_pred = out["pred_ret"].numpy().ravel()
        v_pred = out["pred_vol"].numpy().ravel()
        t_pred = torch.sigmoid(out["logit_tail"]).numpy().ravel()

    utility = (
        zscore(r_pred)
        - req.lambda_vol * zscore(v_pred)
        - req.gamma_tail * zscore(t_pred)
    )
    weights = softmax_weights(utility, temperature=req.temperature, max_weight=req.max_weight)

    recs = [
        AssetRecommendation(
            ticker=req.assets[i].ticker,
            weight=round(float(weights[i]), 6),
            pred_ret=round(float(r_pred[i]), 6),
            pred_vol=round(float(v_pred[i]), 6),
            p_tail=round(float(t_pred[i]), 6),
        )
        for i in range(len(req.assets))
    ]
    return PortfolioResponse(recommendations=recs)