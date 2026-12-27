#!/usr/bin/env python3
"""Fetch Open-Meteo history, train quantile models, conformalize, evaluate."""

from __future__ import annotations

import json
import math
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cities import AQ_HOURLY, CITIES, WEATHER_HOURLY  # noqa: E402
from smog_ml import (  # noqa: E402
    FEATURE_COLUMNS,
    HORIZONS,
    build_supervised,
    conformal_quantile,
    coverage_and_width,
    mae,
    persist_metrics,
)

DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
START = "2026-09-20"
END_HIST = "2026-12-26"
ALPHA = 0.10  # 90 percent intervals


def fetch_json(url: str, retries: int = 4) -> dict:
    last_err = None
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "SmogWindow/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            if payload.get("error"):
                raise RuntimeError(payload.get("reason") or "API error")
            return payload
        except (urllib.error.URLError, TimeoutError, RuntimeError, json.JSONDecodeError) as exc:
            last_err = exc
            time.sleep(1.5 * (i + 1))
    raise RuntimeError(f"Failed to fetch {url}: {last_err}")


def hourly_frame(payload: dict, columns: list[str]) -> pd.DataFrame:
    hourly = payload.get("hourly") or {}
    times = hourly.get("time") or []
    frame = pd.DataFrame({"time": pd.to_datetime(times)})
    for col in columns:
        values = hourly.get(col)
        if values is None:
            frame[col] = np.nan
        else:
            frame[col] = pd.to_numeric(pd.Series(values), errors="coerce")
    return frame


def fetch_city_history(city_id: str, meta: dict) -> pd.DataFrame:
    aq_q = urllib.parse.urlencode(
        {
            "latitude": meta["lat"],
            "longitude": meta["lon"],
            "hourly": ",".join(AQ_HOURLY),
            "start_date": START,
            "end_date": END_HIST,
            "timezone": meta["tz"],
        }
    )
    wx_q = urllib.parse.urlencode(
        {
            "latitude": meta["lat"],
            "longitude": meta["lon"],
            "hourly": ",".join(WEATHER_HOURLY),
            "start_date": START,
            "end_date": END_HIST,
            "timezone": meta["tz"],
        }
    )
    aq = hourly_frame(
        fetch_json(f"https://air-quality-api.open-meteo.com/v1/air-quality?{aq_q}"),
        AQ_HOURLY,
    )
    wx = hourly_frame(
        fetch_json(f"https://historical-forecast-api.open-meteo.com/v1/forecast?{wx_q}"),
        WEATHER_HOURLY,
    )
    merged = aq.merge(wx, on="time", how="inner")
    merged["city"] = city_id
    return merged


def fetch_city_live_cache(city_id: str, meta: dict) -> dict:
    aq_q = urllib.parse.urlencode(
        {
            "latitude": meta["lat"],
            "longitude": meta["lon"],
            "hourly": ",".join(AQ_HOURLY),
            "past_days": 3,
            "forecast_days": 2,
            "timezone": meta["tz"],
        }
    )
    wx_q = urllib.parse.urlencode(
        {
            "latitude": meta["lat"],
            "longitude": meta["lon"],
            "hourly": ",".join(WEATHER_HOURLY),
            "past_days": 3,
            "forecast_days": 2,
            "timezone": meta["tz"],
        }
    )
    aq = fetch_json(f"https://air-quality-api.open-meteo.com/v1/air-quality?{aq_q}")
    wx = fetch_json(f"https://api.open-meteo.com/v1/forecast?{wx_q}")
    return {"city": city_id, "air_quality": aq, "weather": wx}


def time_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    times = np.sort(df["origin_time"].unique())
    n = len(times)
    t_train = times[int(n * 0.70)]
    t_cal = times[int(n * 0.85)]
    train = df[df["origin_time"] < t_train]
    cal = df[(df["origin_time"] >= t_train) & (df["origin_time"] < t_cal)]
    test = df[df["origin_time"] >= t_cal]
    return train, cal, test


def fit_quantile(X: np.ndarray, y: np.ndarray, q: float) -> HistGradientBoostingRegressor:
    model = HistGradientBoostingRegressor(
        loss="quantile",
        quantile=q,
        max_iter=140,
        max_depth=6,
        learning_rate=0.08,
        min_samples_leaf=40,
        l2_regularization=0.1,
        random_state=42,
    )
    model.fit(X, y)
    return model


def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)

    frames = []
    live = {}
    for city_id, meta in CITIES.items():
        print(f"Fetching history for {meta['name']}...")
        hist = fetch_city_history(city_id, meta)
        hist_path = DATA_DIR / f"history_{city_id}.csv"
        hist.to_csv(hist_path, index=False)
        frames.append(hist)
        print(f"  {len(hist)} hourly rows")
        try:
            live[city_id] = fetch_city_live_cache(city_id, meta)
            print("  cached live snapshot")
        except Exception as exc:  # noqa: BLE001
            print(f"  live cache failed: {exc}")
        time.sleep(0.4)

    history = pd.concat(frames, ignore_index=True)
    history.to_csv(DATA_DIR / "history_all.csv", index=False)
    (DATA_DIR / "live_cache.json").write_text(json.dumps(live), encoding="utf-8")

    print("Building supervised table...")
    supervised = build_supervised(history)
    supervised.to_csv(DATA_DIR / "supervised_sample.csv", index=False)
    train, cal, test = time_split(supervised)
    print(f"rows train={len(train)} cal={len(cal)} test={len(test)}")

    X_train = train[FEATURE_COLUMNS].to_numpy(dtype=float)
    y_train = train["target"].to_numpy(dtype=float)
    X_cal = cal[FEATURE_COLUMNS].to_numpy(dtype=float)
    y_cal = cal["target"].to_numpy(dtype=float)
    X_test = test[FEATURE_COLUMNS].to_numpy(dtype=float)
    y_test = test["target"].to_numpy(dtype=float)

    print("Training quantile models...")
    models = {
        "q10": fit_quantile(X_train, y_train, 0.10),
        "q50": fit_quantile(X_train, y_train, 0.50),
        "q90": fit_quantile(X_train, y_train, 0.90),
    }

    cal_lo = models["q10"].predict(X_cal)
    cal_hi = models["q90"].predict(X_cal)
    qhat = conformal_quantile(y_cal, cal_lo, cal_hi, ALPHA)
    print(f"conformal qhat={qhat:.3f}")

    pred = models["q50"].predict(X_test)
    lo = models["q10"].predict(X_test) - qhat
    hi = models["q90"].predict(X_test) + qhat
    lo = np.maximum(lo, 0.0)

    persist = test["pm25_lag0"].to_numpy(dtype=float)
    raw_lo = models["q10"].predict(X_test)
    raw_hi = models["q90"].predict(X_test)

    model_mae = mae(y_test, pred)
    persist_mae = mae(y_test, persist)
    cov, width = coverage_and_width(y_test, lo, hi)
    raw_cov, raw_width = coverage_and_width(y_test, np.maximum(raw_lo, 0.0), raw_hi)

    by_horizon = []
    for h in HORIZONS:
        mask = test["horizon"].to_numpy() == h
        if not np.any(mask):
            continue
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
        if not np.any(mask):
            continue
        c_cov, c_width = coverage_and_width(y_test[mask], lo[mask], hi[mask])
        by_city.append(
            {
                "city": city_id,
                "name": CITIES[city_id]["name"],
                "mae": round(mae(y_test[mask], pred[mask]), 3),
                "persistence_mae": round(mae(y_test[mask], persist[mask]), 3),
                "coverage": round(c_cov, 4),
                "mean_width": round(c_width, 3),
                "n": int(mask.sum()),
            }
        )

    metrics = {
        "trained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "data_start": START,
        "data_end": END_HIST,
        "n_history_hours": int(len(history)),
        "n_train": int(len(train)),
        "n_cal": int(len(cal)),
        "n_test": int(len(test)),
        "split": "time ordered: first 70 percent train, next 15 percent calibration, last 15 percent test",
        "target": "hourly PM2.5 at origin plus horizon, horizons 1 to 24",
        "interval_nominal": 0.90,
        "conformal_qhat": round(float(qhat), 4),
        "model_mae": round(model_mae, 3),
        "persistence_mae": round(persist_mae, 3),
        "mae_skill_vs_persistence": round(1.0 - (model_mae / persist_mae), 4) if persist_mae else None,
        "coverage_conformal": round(cov, 4),
        "mean_interval_width": round(width, 3),
        "coverage_raw_quantile": round(raw_cov, 4),
        "mean_raw_interval_width": round(raw_width, 3),
        "by_horizon": by_horizon,
        "by_city": by_city,
        "units": "ug/m3",
        "baseline": "persistence: forecast equals PM2.5 at the origin hour",
    }
    persist_metrics(MODEL_DIR / "metrics.json", metrics)
    joblib.dump(
        {
            "models": models,
            "qhat": float(qhat),
            "features": FEATURE_COLUMNS,
            "alpha": ALPHA,
        },
        MODEL_DIR / "quantile_models.joblib",
    )
    print(json.dumps({k: metrics[k] for k in [
        "model_mae", "persistence_mae", "coverage_conformal", "mean_interval_width",
        "coverage_raw_quantile", "n_test", "conformal_qhat"
    ]}, indent=2))


if __name__ == "__main__":
    main()
