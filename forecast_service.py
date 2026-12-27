"""Live and cached forecast assembly for the web app."""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from cities import AQ_HOURLY, CITIES, PROFILES, WEATHER_HOURLY
from smog_ml import (
    FEATURE_COLUMNS,
    HORIZONS,
    add_lags,
    add_time_features,
    aqi_band,
    classify_hour,
    explain_forecast,
    find_windows,
    load_metrics,
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"


def fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "SmogWindow/1.0"})
    with urllib.request.urlopen(req, timeout=25) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    if payload.get("error"):
        raise RuntimeError(payload.get("reason") or "API error")
    return payload


def hourly_frame(payload: dict, columns: list[str]) -> pd.DataFrame:
    hourly = payload.get("hourly") or {}
    frame = pd.DataFrame({"time": pd.to_datetime(hourly.get("time") or [])})
    for col in columns:
        values = hourly.get(col)
        frame[col] = pd.to_numeric(pd.Series(values if values is not None else [np.nan] * len(frame)), errors="coerce")
    return frame


class ForecastService:
    def __init__(self) -> None:
        bundle = joblib.load(MODEL_DIR / "quantile_models.joblib")
        self.models = bundle["models"]
        self.qhat = float(bundle["qhat"])
        self.city_qhat = {k: float(v) for k, v in (bundle.get("city_qhat") or {}).items()}
        self.metrics = load_metrics(MODEL_DIR / "metrics.json")
        cache_path = DATA_DIR / "live_cache.json"
        self.live_cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}

    def _live_or_cache(self, city_id: str) -> tuple[pd.DataFrame, str]:
        meta = CITIES[city_id]
        try:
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
            aq = hourly_frame(
                fetch_json(f"https://air-quality-api.open-meteo.com/v1/air-quality?{aq_q}"),
                AQ_HOURLY,
            )
            wx = hourly_frame(
                fetch_json(f"https://api.open-meteo.com/v1/forecast?{wx_q}"),
                WEATHER_HOURLY,
            )
            merged = aq.merge(wx, on="time", how="inner")
            merged["city"] = city_id
            return merged, "live"
        except Exception:
            try:
                return self._fallback_recent(city_id), "fallback"
            except Exception:
                cached = self.live_cache.get(city_id)
                if cached:
                    aq = hourly_frame(cached["air_quality"], AQ_HOURLY)
                    wx = hourly_frame(cached["weather"], WEATHER_HOURLY)
                    merged = aq.merge(wx, on="time", how="left")
                    merged[WEATHER_HOURLY] = merged[WEATHER_HOURLY].ffill()
                    merged["city"] = city_id
                    return merged, "live-cache"
                hist = pd.read_csv(DATA_DIR / f"history_{city_id}.csv", parse_dates=["time"])
                hist["city"] = city_id
                return hist, "history-cache"

    def _fallback_recent(self, city_id: str) -> pd.DataFrame:
        meta = CITIES[city_id]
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
        aq = hourly_frame(
            fetch_json(f"https://air-quality-api.open-meteo.com/v1/air-quality?{aq_q}"),
            AQ_HOURLY,
        )
        end = pd.Timestamp.utcnow().tz_localize(None).normalize()
        start = end - pd.Timedelta(days=4)
        wx_q = urllib.parse.urlencode(
            {
                "latitude": meta["lat"],
                "longitude": meta["lon"],
                "hourly": ",".join(WEATHER_HOURLY),
                "start_date": start.strftime("%Y-%m-%d"),
                "end_date": end.strftime("%Y-%m-%d"),
                "timezone": meta["tz"],
            }
        )
        wx = hourly_frame(
            fetch_json(f"https://historical-forecast-api.open-meteo.com/v1/forecast?{wx_q}"),
            WEATHER_HOURLY,
        )
        merged = aq.merge(wx, on="time", how="left")
        merged["city"] = city_id
        # Carry the last known weather into hours that only air quality covers.
        weather_cols = WEATHER_HOURLY
        merged[weather_cols] = merged[weather_cols].ffill()
        return merged

    def forecast(self, city_id: str, profile_id: str) -> dict:
        if city_id not in CITIES:
            raise KeyError("unknown city")
        if profile_id not in PROFILES:
            raise KeyError("unknown profile")

        frame, source = self._live_or_cache(city_id)
        frame = add_lags(add_time_features(frame))
        now_local = pd.Timestamp.now(tz=CITIES[city_id]["tz"]).tz_localize(None)
        observed = frame[
            (frame["time"] <= now_local)
            & frame["pm2_5"].notna()
            & frame["pm25_lag24"].notna()
            & frame["temperature_2m"].notna()
        ].copy()
        if observed.empty:
            raise RuntimeError("not enough recent observations")

        # Origin is the latest hour that already has a PM2.5 observation.
        origin = observed.iloc[-1]
        origin_time = pd.Timestamp(origin["time"])
        future = frame[frame["time"] > origin_time].head(24)
        if len(future) < 24:
            # If the live feed has no future weather, tile the last known weather.
            last = frame.iloc[-1]
            extra = []
            for h in range(1, 25 - len(future)):
                row = last.copy()
                row["time"] = origin_time + pd.Timedelta(hours=len(future) + h)
                extra.append(row)
            if extra:
                future = pd.concat([future, pd.DataFrame(extra)], ignore_index=True)
            future = future.head(24)

        rows = []
        for i, h in enumerate(HORIZONS):
            tgt = future.iloc[i] if i < len(future) else future.iloc[-1]
            target_hour = pd.Timestamp(tgt["time"]).hour
            rec = {col: origin.get(col, np.nan) for col in FEATURE_COLUMNS}
            rec["horizon"] = float(h)
            rec["target_hour_sin"] = float(np.sin(2 * np.pi * target_hour / 24.0))
            rec["target_hour_cos"] = float(np.cos(2 * np.pi * target_hour / 24.0))
            rec["wx_temp_target"] = float(tgt.get("temperature_2m", origin["temperature_2m"]))
            rec["wx_wind_target"] = float(tgt.get("wind_speed_10m", origin["wind_speed_10m"]))
            rec["wx_blh_target"] = float(tgt.get("boundary_layer_height", origin["boundary_layer_height"]))
            inv = tgt.get("inversion_180", origin.get("inversion_180"))
            rec["wx_inversion_target"] = float(inv) if pd.notna(inv) else 0.0
            rec["wx_humidity_target"] = float(tgt.get("relative_humidity_2m", origin["relative_humidity_2m"]))
            rec["city_code"] = float(origin["city_code"])
            rows.append(rec)

        X = pd.DataFrame(rows)[FEATURE_COLUMNS].to_numpy(dtype=float)
        q10 = self.models["q10"].predict(X)
        q50 = self.models["q50"].predict(X)
        q90 = self.models["q90"].predict(X)
        qhat = self.qhat
        lo = np.maximum(q10 - qhat, 0.0)
        hi = q90 + qhat
        # Keep the median inside the conformal band.
        q50 = np.minimum(np.maximum(q50, lo), hi)

        threshold = PROFILES[profile_id]["threshold"]
        hours = []
        for i, h in enumerate(HORIZONS):
            ts = pd.Timestamp(future.iloc[i]["time"]) if i < len(future) else origin_time + pd.Timedelta(hours=h)
            median = float(max(q50[i], 0.0))
            upper = float(max(hi[i], median))
            lower = float(max(min(lo[i], median), 0.0))
            status = classify_hour(median, upper, threshold)
            hours.append(
                {
                    "horizon": h,
                    "time": ts.isoformat(),
                    "label": ts.strftime("%H:%M"),
                    "day_label": ts.strftime("%a %H:%M"),
                    "pm25": round(median, 1),
                    "lower": round(lower, 1),
                    "upper": round(upper, 1),
                    "status": status,
                    "wind": None if pd.isna(future.iloc[i].get("wind_speed_10m")) else round(float(future.iloc[i]["wind_speed_10m"]), 1),
                    "blh": None if pd.isna(future.iloc[i].get("boundary_layer_height")) else round(float(future.iloc[i]["boundary_layer_height"]), 0),
                    "inversion": None if pd.isna(future.iloc[i].get("inversion_180")) else round(float(future.iloc[i]["inversion_180"]), 2),
                }
            )

        current_pm = float(origin["pm2_5"])
        weather_now = {
            "temperature_2m": None if pd.isna(origin["temperature_2m"]) else round(float(origin["temperature_2m"]), 1),
            "wind_speed_10m": None if pd.isna(origin["wind_speed_10m"]) else round(float(origin["wind_speed_10m"]), 1),
            "boundary_layer_height": None if pd.isna(origin["boundary_layer_height"]) else round(float(origin["boundary_layer_height"]), 0),
            "inversion_180": None if pd.isna(origin.get("inversion_180")) else round(float(origin["inversion_180"]), 2),
            "relative_humidity_2m": None if pd.isna(origin["relative_humidity_2m"]) else round(float(origin["relative_humidity_2m"]), 0),
        }
        outdoor = find_windows(hours, threshold, "outdoor")
        ventilate = find_windows(hours, threshold, "ventilate")
        explanation = explain_forecast(city_id, profile_id, hours, weather_now)

        return {
            "city": {"id": city_id, **CITIES[city_id]},
            "profile": {"id": profile_id, **PROFILES[profile_id]},
            "source": source,
            "origin_time": origin_time.isoformat(),
            "generated_at": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
            "current": {
                "pm25": round(current_pm, 1),
                "band": aqi_band(current_pm),
                "weather": weather_now,
            },
            "hours": hours,
            "outdoor_windows": outdoor,
            "ventilation_windows": ventilate,
            "explanation": explanation,
            "metrics": {
                "model_mae": self.metrics["model_mae"],
                "persistence_mae": self.metrics["persistence_mae"],
                "coverage_conformal": self.metrics["coverage_conformal"],
                "mean_interval_width": self.metrics["mean_interval_width"],
                "n_test": self.metrics["n_test"],
                "interval_nominal": self.metrics["interval_nominal"],
                "mae_skill_vs_persistence": self.metrics["mae_skill_vs_persistence"],
            },
            "disclaimer": "SmogWindow is a planning aid. It is not medical advice.",
        }
