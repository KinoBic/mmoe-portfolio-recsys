import torch
import torch.nn as nn
import torch.nn.functional as F

print("PyTorch version:", torch.__version__)
print("Device:", "cuda" if torch.cuda.is_available() else "cpu")

class Expert(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TaskTower(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MMoEPortfolioNet(nn.Module):
    def __init__(
        self,
        num_features: int,
        num_tickers: int,
        num_months: int,
        ticker_embed_dim: int = 4,
        month_embed_dim: int = 4,
        num_experts: int = 4,
        expert_hidden_dim: int = 64,
        expert_out_dim: int = 32,
        tower_hidden_dim: int = 16,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.num_tasks = 3

        # Shared Embeddings
        self.ticker_embed = nn.Embedding(num_tickers, ticker_embed_dim)
        self.month_embed = nn.Embedding(num_months, month_embed_dim)

        in_dim = num_features + ticker_embed_dim + month_embed_dim
        self.input_norm = nn.LayerNorm(in_dim)

        # Shared Expert Pool
        self.experts = nn.ModuleList(
            [Expert(in_dim, expert_hidden_dim, expert_out_dim, dropout) for _ in range(num_experts)]
        )

        # Task-Specific Gating Networks
        self.gates = nn.ModuleList(
            [nn.Linear(in_dim, num_experts) for _ in range(self.num_tasks)]
        )

        # Task-Specific Towers
        self.tower_ret = TaskTower(expert_out_dim, tower_hidden_dim, dropout)
        self.tower_vol = TaskTower(expert_out_dim, tower_hidden_dim, dropout)
        self.tower_tail = TaskTower(expert_out_dim, tower_hidden_dim, dropout)

    def forward(
        self,
        x_num: torch.Tensor,
        ticker_id: torch.Tensor,
        month: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        # 1. Concatenate dense + embedded categorical features
        t_emb = self.ticker_embed(ticker_id)
        m_emb = self.month_embed(month)
        x = self.input_norm(torch.cat([x_num, t_emb, m_emb], dim=-1))  # [B, in_dim]

        # 2. Compute all expert outputs: [B, K, expert_out_dim]
        expert_outs = torch.stack([exp(x) for exp in self.experts], dim=1)

        # 3. Compute task-specific gated mixtures
        task_inputs = []
        gate_weights = []
        for gate in self.gates:
            w = F.softmax(gate(x), dim=-1)                # [B, K]
            gate_weights.append(w)
            mixed = torch.sum(w.unsqueeze(-1) * expert_outs, dim=1)  # [B, expert_out_dim]
            task_inputs.append(mixed)

        # 4. Task-Specific Predictions
        pred_ret = self.tower_ret(task_inputs[0])
        pred_vol = F.softplus(self.tower_vol(task_inputs[1]))  # Strictly positive
        logit_tail = self.tower_tail(task_inputs[2])           # Raw logit for BCEWithLogitsLoss

        return {
            "pred_ret": pred_ret,
            "pred_vol": pred_vol,
            "logit_tail": logit_tail,
            "gate_weights": gate_weights,  # Useful later for interpretability!
        }