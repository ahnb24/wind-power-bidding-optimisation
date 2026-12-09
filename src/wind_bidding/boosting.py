"""Native, CPU-only point regression for the two tree boosting libraries."""

from pathlib import Path

import numpy as np
import pandas as pd

from .download import write_atomic


def fit_model(family: str, features: pd.DataFrame, target: np.ndarray, candidate: dict, seed: int,
              *, quantile: float | None = None):
    values = features.to_numpy(dtype=np.float32)
    names = features.columns.tolist()
    if family == "lightgbm":
        import lightgbm as lgb

        params = {"objective": "regression", "verbosity": -1, "num_threads": 1, "seed": seed,
                  "deterministic": True, "force_col_wise": True, "max_depth": candidate["depth"],
                  "num_leaves": 2 ** candidate["depth"], "learning_rate": candidate["learning_rate"],
                  "min_data_in_leaf": candidate["min_leaf"], "lambda_l2": 5}
        if quantile is not None:
            if not 0 < quantile < 1:
                raise ValueError("Quantile level must lie strictly between 0 and 1")
            params.update(objective="quantile", alpha=quantile)
        return lgb.train(params, lgb.Dataset(values, label=target, feature_name=names),
                         num_boost_round=candidate["rounds"])
    if family == "xgboost":
        if quantile is not None:
            raise ValueError("This XGBoost adapter trains point forecasts")
        import xgboost as xgb

        params = {"objective": "reg:squarederror", "tree_method": "hist", "device": "cpu", "nthread": 1,
                  "seed": seed, "max_depth": candidate["depth"], "eta": candidate["learning_rate"],
                  "min_child_weight": candidate["min_leaf"], "lambda": 5}
        return xgb.train(params, xgb.DMatrix(values, label=target, feature_names=names, nthread=1),
                         num_boost_round=candidate["rounds"])
    raise ValueError(f"Unknown boosting library: {family}")


def predict_model(family: str, model, features: pd.DataFrame) -> np.ndarray:
    values = features.to_numpy(dtype=np.float32)
    if family == "lightgbm":
        return model.predict(values, num_threads=1)
    if family == "xgboost":
        import xgboost as xgb

        return model.predict(xgb.DMatrix(values, feature_names=features.columns.tolist(), nthread=1))
    raise ValueError(f"Unknown boosting library: {family}")


def save_model(family: str, model, path: Path) -> None:
    if family == "lightgbm":
        write_atomic(path, model.model_to_string().encode())
    elif family == "xgboost":
        write_atomic(path, bytes(model.save_raw(raw_format="ubj")))
    else:
        raise ValueError(f"Unknown boosting library: {family}")


def load_model(family: str, path: Path):
    if family == "lightgbm":
        import lightgbm as lgb

        return lgb.Booster(model_file=str(path))
    if family == "xgboost":
        import xgboost as xgb

        model = xgb.Booster({"nthread": 1})
        model.load_model(path)
        return model
    raise ValueError(f"Unknown boosting library: {family}")
