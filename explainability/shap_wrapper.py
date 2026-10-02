"""PyTorch output wrapper used by the manuscript SHAP analysis."""

from __future__ import annotations

from typing import Literal

import torch
from torch import nn


ShapTarget = Literal[
    "yhat", "p_low", "p_mid", "p_high", "y_low", "y_mid", "y_high"
]


class TFTShapWrapper(nn.Module):
    """Convert TFT outputs into a scalar output for SHAP.

    ``yhat`` is the final soft-mixed quantile prediction used for Figure 7.
    The wrapper also supports the three gate probabilities and expert outputs.
    For STL and MTL outputs, ``yhat`` selects the requested regression quantile.
    """

    def __init__(
        self,
        base_model: nn.Module,
        target: ShapTarget = "yhat",
        quantile_idx: int = 1,
        horizon_idx: int = -1,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.target = target
        self.quantile_idx = quantile_idx
        self.horizon_idx = horizon_idx

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self.base_model(x)

        if torch.is_tensor(output):
            if self.target != "yhat":
                raise ValueError("Tensor-valued STL output only supports target='yhat'.")
            return output[:, self.horizon_idx, self.quantile_idx].unsqueeze(-1)

        if "y_q" in output:
            if self.target != "yhat":
                raise ValueError("MTL output only supports target='yhat' in this wrapper.")
            return output["y_q"][:, self.horizon_idx, self.quantile_idx].unsqueeze(-1)

        required = {
            "logit_low",
            "logit_high_cond",
            "y_low_q",
            "y_mid_q",
            "y_high_q",
        }
        missing = required.difference(output)
        if missing:
            raise KeyError(f"Missing stage-guided output keys: {sorted(missing)}")

        logit_low = output["logit_low"][:, self.horizon_idx, 0]
        logit_high_cond = output["logit_high_cond"][:, self.horizon_idx, 0]
        p_low = torch.sigmoid(logit_low)
        p_high_cond = torch.sigmoid(logit_high_cond)
        p_mid = (1.0 - p_low) * (1.0 - p_high_cond)
        p_high = (1.0 - p_low) * p_high_cond

        y_low = output["y_low_q"][:, self.horizon_idx, self.quantile_idx]
        y_mid = output["y_mid_q"][:, self.horizon_idx, self.quantile_idx]
        y_high = output["y_high_q"][:, self.horizon_idx, self.quantile_idx]

        values = {
            "yhat": p_low * y_low + p_mid * y_mid + p_high * y_high,
            "p_low": p_low,
            "p_mid": p_mid,
            "p_high": p_high,
            "y_low": y_low,
            "y_mid": y_mid,
            "y_high": y_high,
        }
        if self.target not in values:
            raise ValueError(f"Unknown SHAP target: {self.target}")
        return values[self.target].unsqueeze(-1)


__all__ = ["ShapTarget", "TFTShapWrapper"]
