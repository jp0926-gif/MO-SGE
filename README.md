# MO-SGE

Model definitions and loss functions for **Threshold-Aware Stage-Guided Experts for Management-Oriented Harmful Algal Bloom Forecasting**.

## Scope

This repository provides model implementations and site-level data in `Data/`.
The supplied data are preserved unchanged, including missing values.
Trained weights, preprocessing, training loops, hyperparameter-search jobs, results,
and SHAP utilities are not included.

## Models

| Module | Class | Description |
| --- | --- | --- |
| `models/stl.py` | `STL` | Single-task TFT quantile regression |
| `models/weighted_stl.py` | `WeightedSTL` | Same STL architecture with `StageWeightedQuantileLoss` |
| `models/mtl.py` | `MTL` | Shared regression and warning-stage classification |
| `models/mtl_asl.py` | `MTLASL` | MTL with asymmetric classification loss |
| `models/sge_bce.py` | `SGEBCE` | Stage-guided experts with binary gate supervision |
| `models/sge_asl_as.py` | `SGEASL` / `SGEASLAS` | Stage-guided experts with asymmetric gate supervision |
| `models/uniform_sge_asl.py` | `UniformSGEASL` | Equal expert mixing in prediction and regression loss |
| `models/xgboost_baseline.py` | `XGBoostBaseline` | Tabular gradient-boosting baseline |

`SGEASL` is exported from `models`; the historical `SGEASLAS` alias and module
filename remain available. TFT modules retain the original `TFT` class name.

## Usage

```python
from models import STL, WeightedSTL, MTL, MTLASL, SGEBCE, SGEASL, UniformSGEASL
from models.weighted_stl import StageWeightedQuantileLoss
from models.uniform_sge_asl import hurdle3_quantile_loss_soft as uniform_loss
from models.xgboost_baseline import XGBoostBaseline
```

TFT constructors require feature mappings, categorical cardinalities, static,
known-future and observed-input definitions, encoder length, quantiles, and backbone
hyperparameters. Inputs have shape `(batch, encoder + decoder time, features)`.
Use the feature order and preprocessing associated with the model being trained.

- **Weighted STL:** use the stage-weighted loss when fitting the unchanged STL
  architecture. Pass the selected stage weights explicitly. Targets are on the
  `log10(1 + C)` scale; the original training-code threshold comparisons are retained.
- **Uniform SGE-ASL:** `y_quantiles` is the arithmetic mean of the three expert
  outputs. Use this module's `uniform_loss`, not the parent routing loss, during
  training. Gate outputs and ASL supervision remain present; stage weights are
  retained. Use `beta_reg_true=0` for the reported formulation. ASL parameters are
  arguments to the loss; use `AdaptiveASL` below to update gate-2 asymmetry.
- **SGE-BCE / SGE-ASL:** the original modules return gate logits and expert quantiles.
  Prediction weights are `p0 = sigmoid(logit_low)`,
  `p2 = (1 - p0) * sigmoid(logit_high_cond)`, and `p1 = 1 - p0 - p2`.
  Combine the corresponding expert outputs with these weights.
- **XGBoost:** features comprise 14 historical days, seven future temperature
  inputs, and the first encoder day's season indicator. Pass observed targets only
  and a validation `eval_set` to `fit`. Predictions are on the nonnegative
  `log10(1 + C)` scale. Site-specific hyperparameter selection remains external.

The published comparison used a seven-day lead time and the median quantile for
TFT evaluation. Model classes alone do not select hyperparameters or checkpoints.

## Adaptive ASL

Both `models/sge_asl_as.py` and `models/uniform_sge_asl.py` include an
`AdaptiveASL` controller with the same update rule. Initialize it once
per training run with the site-specific starting `gamma_neg` (2, 3, or 4).
Pass `controller.gamma_neg` as `g2_gamma_neg` to the existing loss function.
After `optimizer.step()`, call `controller.update(outputs, target_last_log)`
using the same forward outputs and **observed-target samples only**. Do not
call `update` during validation or inference. Preserve the controller across epochs.

The update is `gamma_neg += 0.01 * (0 - delta_p)`, clipped to [1, 6], where
`delta_p` is the mean high-stage probability for observed high-stage samples
minus the mean correct-class probability for observed mid-stage samples.
If either group is absent from the batch, gamma is unchanged. The loss and
model classes alone do not automatically invoke this update.

```python
from models.sge_asl_as import AdaptiveASL
# For Uniform SGE-ASL: from models.uniform_sge_asl import AdaptiveASL
controller = AdaptiveASL(gamma_neg=3.0)  # use the selected site initialization
```

## Installation

Python 3.10 or later:

```bash
pip install -r requirements.txt
```

Trained model weights are not distributed here. Please cite the associated
manuscript when using these data or code in academic work.
