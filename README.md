# MO-SGE

Model definitions and loss functions for **Threshold-Aware Stage-Guided Experts for Management-Oriented Harmful Algal Bloom Forecasting**.

## Scope

This repository provides model implementations. Monitoring data, trained weights,
preprocessing, training loops, hyperparameter-search jobs, results, and SHAP utilities
are not included. It is not an end-to-end experiment reproduction package.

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
  arguments to the loss; the external training loop supplies any adaptive updates.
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

## Installation

Python 3.10 or later:

```bash
pip install -r requirements.txt
```

No study data or trained model weights are distributed here. Please cite the
associated manuscript when using this code in academic work.
