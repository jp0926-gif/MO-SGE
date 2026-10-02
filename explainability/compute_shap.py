"""Gradient SHAP calculation for MO-SGE-family models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import torch
from torch import nn

from .shap_wrapper import ShapTarget, TFTShapWrapper


@dataclass(frozen=True)
class ShapResult:
    """Raw SHAP values and the input samples that were explained."""

    shap_values: np.ndarray
    samples: np.ndarray


def stage_mask(
    targets: np.ndarray,
    flags: Optional[np.ndarray] = None,
    stage: Optional[str] = None,
    thresholds: Sequence[float] = (np.log10(1001.0), np.log10(10001.0)),
) -> np.ndarray:
    """Build the observed/stage mask used for the manuscript analysis.

    Targets and thresholds are expected on the model's log10(1 + x) scale.
    A flag value of zero denotes an observed, non-imputed target.
    """

    y = np.asarray(targets, dtype=np.float32).reshape(-1)
    mask = np.ones(y.shape[0], dtype=bool)
    if flags is not None:
        mask &= np.asarray(flags).reshape(-1) == 0
    if stage is None:
        return mask

    th1, th2 = map(float, thresholds)
    key = stage.lower().replace("-", "").replace("_", "")
    if key in {"stage0", "low"}:
        mask &= y <= th1
    elif key in {"stage1", "mid"}:
        mask &= (y > th1) & (y <= th2)
    elif key in {"stage2", "high"}:
        mask &= y > th2
    elif key in {"stage12", "bloom"}:
        mask &= y > th1
    elif key in {"stage01", "nonhigh"}:
        mask &= y <= th2
    else:
        raise ValueError(f"Unsupported stage group: {stage}")
    return mask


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


__all__ = ["GradientShapExplainer", "ShapResult", "stage_mask"]
