# MO-SGE

Model definitions and SHAP analysis components for **Management-Oriented Stage-Guided Experts (MO-SGE)**, a Temporal Fusion Transformer framework for cyanobacterial cell-count forecasting.

## Repository scope

This repository intentionally contains only the neural-network definitions, model-specific loss functions, and SHAP components used in the study. It does not include monitoring data, trained checkpoints, hyperparameter-search scripts, site-specific configuration, result files, plotting scripts, or cluster job files.

## Model modules

| Module | Public class | Description |
|---|---|---|
| `models/stl.py` | `STL` | Single-task TFT regression with quantile loss |
| `models/mtl.py` | `MTL` | Joint regression and three-class warning-stage classification |
| `models/mtl_asl.py` | `MTLASL` | MTL model with multiclass asymmetric classification loss |
| `models/sge_bce.py` | `SGEBCE` | Stage-guided experts with hierarchical binary gate supervision |
| `models/sge_asl_as.py` | `SGEASLAS` | Stage-guided experts with asymmetric gate loss and adaptive stage-specific training |

Each module preserves the `TFT` class name used in the original training code and additionally exports the descriptive alias shown above. The supporting TFT layers and the loss functions needed to distinguish the model variants are kept in their respective modules.

## SHAP modules

| Module | Contents |
|---|---|
| `explainability/shap_wrapper.py` | Scalar-output wrapper for regression, gate-probability, and expert-head targets |
| `explainability/compute_shap.py` | Observed/stage sample masking and GradientExplainer computation |
| `explainability/aggregate_shap.py` | Encoder/decoder aggregation, within-group normalization, ranking, and Stage 0 versus Stage 1-2 comparison |

The manuscript interpretation used the final soft-mixed median regression output (`yhat`), observed test samples, mean absolute SHAP values aggregated over encoder time steps, and normalization within each site-stage group.

## Inputs and outputs

The model constructors accept the TFT feature definitions used during preprocessing, including column indices, static covariates, known and observed time-dependent variables, categorical cardinalities, encoder length, attention heads, hidden size, embedding dimension, dropout, and output quantiles.

The main forward outputs are:

- **STL:** quantile regression tensor.
- **MTL / MTL-ASL:** `y_q`, `cls_logits`, and attention information.
- **SGE-BCE / SGE-ASL-AS:** hierarchical gate logits (`logit_low`, `logit_high_cond`), three expert quantile outputs (`y_low_q`, `y_mid_q`, `y_high_q`), and attention information.

## Dependencies

- Python 3.10+
- PyTorch
- NumPy
- pandas
- SHAP

## Data availability

No study data or trained model weights are distributed in this code-only repository. Users must prepare tensors with the same feature order and preprocessing conventions used to train their own checkpoints.

## Citation

If this code is used in academic work, please cite the associated manuscript:

> *Threshold-Aware Stage Guided Experts for Management-Oriented Harmful Algal Bloom Forecasting.*
