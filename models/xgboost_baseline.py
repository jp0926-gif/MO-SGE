"""XGBoost baseline using the study's encoder/decoder feature layout."""
import numpy as np
from xgboost import XGBRegressor


class XGBoostBaseline:
    """A site-specific regressor for log10(1 + concentration) targets.

    Supply observed training targets and an observed validation set to fit.
    Hyperparameter search and dataset selection are intentionally external.
    """

    def __init__(self, columns, random_state=42, **params):
        self.columns = list(columns)
        settings = dict(
            n_estimators=2000, early_stopping_rounds=50,
            objective="reg:squarederror", eval_metric="rmse",
            tree_method="hist", n_jobs=2, random_state=random_state,
        )
        settings.update(params)
        self.regressor = XGBRegressor(**settings)

    def transform(self, x):
        """Flatten 14 encoder days, 7 forecast-temperature days, and season."""
        x = np.asarray(x)
        if x.ndim != 3 or x.shape[1] != 21 or x.shape[2] != len(self.columns):
            raise ValueError("Expected (samples, 21, len(columns)) input.")
        past = [i for i, c in enumerate(self.columns) if c != "season"]
        future = [i for i, c in enumerate(self.columns) if "Forecast" in c]
        if self.columns.count("season") != 1 or len(future) != 1:
            raise ValueError("Expected one season column and one Forecast column.")
        values = np.concatenate([
            x[:, :14, past].reshape(len(x), -1),
            x[:, 14:21, future].reshape(len(x), -1),
            x[:, 0, self.columns.index("season")][:, None],
        ], axis=1).astype(np.float32)
        if not np.isfinite(values).all():
            raise ValueError("Input features must be finite after preprocessing.")
        return values

    def fit(self, x, y, *, eval_set, verbose=False):
        """Fit observed samples with validation RMSE early stopping."""
        self.regressor.fit(
            self.transform(x), np.asarray(y).reshape(-1),
            eval_set=[(self.transform(vx), np.asarray(vy).reshape(-1))
                      for vx, vy in eval_set], verbose=verbose,
        )
        return self

    def predict(self, x):
        """Return nonnegative predictions on the log10(1 + C) scale."""
        return np.maximum(self.regressor.predict(self.transform(x)).astype(float), 0.0)


__all__ = ["XGBoostBaseline"]

