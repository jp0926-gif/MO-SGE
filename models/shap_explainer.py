"""SHAP wrapper and explainer classes for TFT-based forecasting models.

Install the optional `shap` package to use GradientShapExplainer. Supply
preprocessed full model inputs and observed-target explanation samples.
Returned values cover all input time steps; select the encoder slice when
summarizing encoder predictor importance. Data selection and plotting are external.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Literal, Optional
import numpy as np
import torch
from torch import nn

ShapTarget = Literal["yhat", "p_low", "p_mid", "p_high", "y_low", "y_mid", "y_high"]


class TFTShapWrapper(nn.Module):
    """Convert TFT outputs into a scalar output for SHAP.

    ``yhat`` is the final quantile prediction of the supplied model.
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

        if "y_quantiles" in output and self.target == "yhat":
            return output["y_quantiles"][:, self.horizon_idx, self.quantile_idx].unsqueeze(-1)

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


@dataclass(frozen=True)
class ShapResult:
    """Raw SHAP values and the input samples that were explained."""

    shap_values: np.ndarray
    samples: np.ndarray


class GradientShapExplainer:
    """Compute GradientExplainer SHAP values for one model output."""

    def __init__(
        self,
        model: nn.Module,
        target: ShapTarget = "yhat",
        quantile_idx: int = 1,
        horizon_idx: int = -1,
        device: Optional[torch.device | str] = None,
    ) -> None:
        self.device = torch.device(
            device if device is not None else ("cuda:0" if torch.cuda.is_available() else "cpu")
        )
        self.model = model.to(self.device).eval()
        self.wrapper = TFTShapWrapper(
            model, target=target, quantile_idx=quantile_idx, horizon_idx=horizon_idx
        ).to(self.device).eval()

    @staticmethod
    def _subsample(
        values: np.ndarray,
        size: Optional[int],
        rng: np.random.Generator,
    ) -> np.ndarray:
        values = np.asarray(values, dtype=np.float32)
        if size is None or size >= len(values):
            return values
        indices = rng.choice(len(values), size=size, replace=False)
        return values[indices]

    def explain(
        self,
        background: np.ndarray,
        samples: np.ndarray,
        background_size: Optional[int] = None,
        explain_size: Optional[int] = None,
        random_state: int = 42,
    ) -> ShapResult:
        """Return SHAP values with shape ``(samples, time, features)``."""

        import shap

        if len(background) == 0:
            raise ValueError("At least one background sample is required.")
        if len(samples) == 0:
            raise ValueError("At least one explanation sample is required.")

        rng = np.random.default_rng(random_state)
        background_np = self._subsample(background, background_size, rng)
        samples_np = self._subsample(samples, explain_size, rng)
        background_tensor = torch.as_tensor(background_np, dtype=torch.float32, device=self.device)
        sample_tensor = torch.as_tensor(samples_np, dtype=torch.float32, device=self.device)

        previous_cudnn = torch.backends.cudnn.enabled
        torch.backends.cudnn.enabled = False
        try:
            explainer = shap.GradientExplainer(self.wrapper, background_tensor)
            values = explainer.shap_values(sample_tensor)
        finally:
            torch.backends.cudnn.enabled = previous_cudnn

        if isinstance(values, list):
            values = values[0]
        values = np.asarray(values)
        if values.ndim == 4 and values.shape[-1] == 1:
            values = values[..., 0]
        if values.ndim != 3:
            raise ValueError(
                f"Unexpected SHAP shape {values.shape}; expected (samples, time, features)."
            )
        return ShapResult(values, sample_tensor.detach().cpu().numpy())

__all__ = ["TFTShapWrapper", "GradientShapExplainer", "ShapResult"]
