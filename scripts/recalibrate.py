#!/usr/bin/env python3
"""Recompute per-city conformal offsets and refresh test metrics."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cities import CITIES  # noqa: E402
from smog_ml import (  # noqa: E402
    FEATURE_COLUMNS,
    HORIZONS,
    build_supervised,
    conformal_quantile,
    coverage_and_width,
    mae,
)

ALPHA = 0.10


def time_split(df: pd.DataFrame):
    times = np.sort(df["origin_time"].unique())
    n = len(times)
    t_train = times[int(n * 0.70)]
    t_cal = times[int(n * 0.85)]
    train = df[df["origin_time"] < t_train]
    cal = df[(df["origin_time"] >= t_train) & (df["origin_time"] < t_cal)]
    test = df[df["origin_time"] >= t_cal]
    return train, cal, test


def main() -> None:
    history = pd.read_csv(ROOT / "data" / "history_all.csv", parse_dates=["time"])
    supervised = build_supervised(history)
    _, cal, test = time_split(supervised)
    bundle = joblib.load(ROOT / "models" / "quantile_models.joblib")
    models = bundle["models"]

    X_cal = cal[FEATURE_COLUMNS].to_numpy(dtype=float)
    y_cal = cal["target"].to_numpy(dtype=float)
    cal_lo = models["q10"].predict(X_cal)
    cal_hi = models["q90"].predict(X_cal)

    city_qhat = {}
    for city_id in CITIES:
        mask = cal["city"].to_numpy() == city_id
        city_qhat[city_id] = conformal_quantile(y_cal[mask], cal_lo[mask], cal_hi[mask], ALPHA)

    X_test = test[FEATURE_COLUMNS].to_numpy(dtype=float)
    y_test = test["target"].to_numpy(dtype=float)
    pred = models["q50"].predict(X_test)
    raw_lo = models["q10"].predict(X_test)
    raw_hi = models["q90"].predict(X_test)
    qhats = test["city"].map(city_qhat).to_numpy(dtype=float)
    lo = np.maximum(raw_lo - qhats, 0.0)
    hi = raw_hi + qhats
    persist = test["pm25_lag0"].to_numpy(dtype=float)

    model_mae = mae(y_test, pred)
    persist_mae = mae(y_test, persist)
    cov, width = coverage_and_width(y_test, lo, hi)
    raw_cov, raw_width = coverage_and_width(y_test, np.maximum(raw_lo, 0.0), raw_hi)

    by_horizon = []
    for h in HORIZONS:
        mask = test["horizon"].to_numpy() == h
        h_cov, h_width = coverage_and_width(y_test[mask], lo[mask], hi[mask])
        by_horizon.append(
            {
                "horizon": int(h),
                "mae": round(mae(y_test[mask], pred[mask]), 3),
                "persistence_mae": round(mae(y_test[mask], persist[mask]), 3),
                "coverage": round(h_cov, 4),
                "mean_width": round(h_width, 3),
            }
        )

    by_city = []
    for city_id in CITIES:
        mask = test["city"].to_numpy() == city_id
        c_cov, c_width = coverage_and_width(y_test[mask], lo[mask], hi[mask])
        by_city.append(
            {
                "city": city_id,
                "name": CITIES[city_id]["name"],
                "mae": round(mae(y_test[mask], pred[mask]), 3),
                "persistence_mae": round(mae(y_test[mask], persist[mask]), 3),
                "coverage": round(c_cov, 4),
                "mean_width": round(c_width, 3),
                "qhat": round(float(city_qhat[city_id]), 3),
                "n": int(mask.sum()),
            }
        )

    metrics = json.loads((ROOT / "models" / "metrics.json").read_text(encoding="utf-8"))
    metrics.update(
        {
            "conformal": "per-city conformalized quantile regression, 90 percent target",
            "city_qhat": {k: round(float(v), 4) for k, v in city_qhat.items()},
            "model_mae": round(model_mae, 3),
            "persistence_mae": round(persist_mae, 3),
            "mae_skill_vs_persistence": round(1.0 - (model_mae / persist_mae), 4),
            "coverage_conformal": round(cov, 4),
            "mean_interval_width": round(width, 3),
            "coverage_raw_quantile": round(raw_cov, 4),
            "mean_raw_interval_width": round(raw_width, 3),
            "by_horizon": by_horizon,
            "by_city": by_city,
        }
    )
    (ROOT / "models" / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    bundle["city_qhat"] = city_qhat
    joblib.dump(bundle, ROOT / "models" / "quantile_models.joblib")
    print(json.dumps({
        "model_mae": metrics["model_mae"],
        "persistence_mae": metrics["persistence_mae"],
        "coverage_conformal": metrics["coverage_conformal"],
        "mean_interval_width": metrics["mean_interval_width"],
        "city_qhat": metrics["city_qhat"],
        "by_city": by_city,
    }, indent=2))


if __name__ == "__main__":
    main()
