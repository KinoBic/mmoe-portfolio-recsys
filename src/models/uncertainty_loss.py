import torch
import torch.nn as nn


class KendallUncertaintyLoss(nn.Module):
    """
    Stabilized Uncertainty Weighting using log(1 + sigma^2) regularization
    (Liebel & Körner, 2018; adapted from Kendall et al., 2018) with clamped log_vars.
    Prevents negative loss collapse and stops tiny regression losses from starving classification.
    """

    def __init__(self, init_log_vars: list[float] | None = None):
        super().__init__()
        if init_log_vars is None:
            init_log_vars = [0.0, 0.0, 0.0]  # [ret, vol, tail]
        self.log_vars = nn.Parameter(torch.tensor(init_log_vars, dtype=torch.float32))

    def forward(
        self,
        loss_ret: torch.Tensor,
        loss_vol: torch.Tensor,
        loss_tail: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        # Clamp log_vars so no task can be multiplied by > e^4 (~55x) or < e^-2 (~0.13x)
        s = torch.clamp(self.log_vars, min=-4.0, max=2.0)

        # Positive-definite regularization: log(1 + exp(s)) >= 0
        weighted_ret = 0.5 * torch.exp(-s[0]) * loss_ret + torch.log1p(torch.exp(s[0]))
        weighted_vol = 0.5 * torch.exp(-s[1]) * loss_vol + torch.log1p(torch.exp(s[1]))
        weighted_tail = torch.exp(-s[2]) * loss_tail + torch.log1p(torch.exp(s[2]))

        total_loss = weighted_ret + weighted_vol + weighted_tail

        with torch.no_grad():
            stats = {
                "w_ret": float(torch.exp(-s[0]).item()),
                "w_vol": float(torch.exp(-s[1]).item()),
                "w_tail": float(torch.exp(-s[2]).item()),
            }
        return total_loss, stats