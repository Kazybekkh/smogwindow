"""Feature building, conformal intervals, windows, and forecast helpers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from cities import CITIES, PROFILES

HORIZONS = list(range(1, 25))
LAGS = [0, 1, 2, 3, 6, 12, 24]

FEATURE_COLUMNS = [
    "horizon",
    "pm25_lag0",
    "pm25_lag1",
    "pm25_lag2",
    "pm25_lag3",
    "pm25_lag6",
    "pm25_lag12",
    "pm25_lag24",
    "pm25_roll6",
    "pm25_roll24",
    "hour_sin",
    "hour_cos",
    "target_hour_sin",
    "target_hour_cos",
    "dow",
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "wind_dir_sin",
    "wind_dir_cos",
    "surface_pressure",
    "boundary_layer_height",
    "cloud_cover",
    "inversion_180",
    "inversion_80",
    "wx_temp_target",
    "wx_wind_target",
    "wx_blh_target",
    "wx_inversion_target",
    "wx_humidity_target",
    "city_code",
]

CITY_CODES = {city_id: i for i, city_id in enumerate(CITIES)}


def _safe_inversion(upper: pd.Series, lower: pd.Series) -> pd.Series:
    return (upper - lower).astype(float)


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["time"] = pd.to_datetime(out["time"])
    out = out.sort_values(["city", "time"]).reset_index(drop=True)
    hour = out["time"].dt.hour
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    out["dow"] = out["time"].dt.dayofweek.astype(float)
    wind_rad = np.deg2rad(out["wind_direction_10m"].astype(float))
    out["wind_dir_sin"] = np.sin(wind_rad)
    out["wind_dir_cos"] = np.cos(wind_rad)
    out["inversion_180"] = _safe_inversion(out["temperature_180m"], out["temperature_2m"])
    out["inversion_80"] = _safe_inversion(out["temperature_80m"], out["temperature_2m"])
    out["city_code"] = out["city"].map(CITY_CODES).astype(float)
    return out


def add_lags(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    grouped = out.groupby("city", sort=False)["pm2_5"]
    for lag in LAGS:
        out[f"pm25_lag{lag}"] = grouped.shift(lag)
    out["pm25_roll6"] = grouped.transform(lambda s: s.rolling(6, min_periods=3).mean())
    out["pm25_roll24"] = grouped.transform(lambda s: s.rolling(24, min_periods=8).mean())
    return out


def build_supervised(history: pd.DataFrame) -> pd.DataFrame:
    base = add_lags(add_time_features(history))
    rows = []
    for city, part in base.groupby("city", sort=False):
        part = part.reset_index(drop=True)
        n = len(part)
        pm = part["pm2_5"].to_numpy(dtype=float)
        for h in HORIZONS:
            if n <= h + 24:
                continue
            origin = part.iloc[: n - h].copy()
            target_idx = np.arange(h, n)
            origin["horizon"] = float(h)
            origin["target"] = pm[target_idx]
            origin["origin_time"] = origin["time"]
            tgt = part.iloc[target_idx]
            origin["target_hour_sin"] = np.sin(2 * np.pi * tgt["time"].dt.hour.to_numpy() / 24.0)
            origin["target_hour_cos"] = np.cos(2 * np.pi * tgt["time"].dt.hour.to_numpy() / 24.0)
            origin["wx_temp_target"] = tgt["temperature_2m"].to_numpy()
            origin["wx_wind_target"] = tgt["wind_speed_10m"].to_numpy()
            origin["wx_blh_target"] = tgt["boundary_layer_height"].to_numpy()
            origin["wx_inversion_target"] = tgt["inversion_180"].to_numpy()
            origin["wx_humidity_target"] = tgt["relative_humidity_2m"].to_numpy()
            origin["target_time"] = tgt["time"].to_numpy()
            rows.append(origin)
    table = pd.concat(rows, ignore_index=True)
    needed = FEATURE_COLUMNS + ["target", "origin_time", "city", "target_time", "pm2_5"]
    table = table.dropna(subset=FEATURE_COLUMNS + ["target"])
    return table[needed]


def conformal_quantile(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float) -> float:
    scores = np.maximum(lo - y, y - hi)
    n = len(scores)
    if n == 0:
        return 0.0
    level = min(1.0, math_ceil_level(n, alpha))
    return float(np.quantile(scores, level, method="higher"))


def math_ceil_level(n: int, alpha: float) -> float:
    rank = int(np.ceil((n + 1) * (1.0 - alpha)))
    rank = min(max(rank, 1), n)
    return rank / n


def mae(y: np.ndarray, pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y - pred)))


def coverage_and_width(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> tuple[float, float]:
    inside = (y >= lo) & (y <= hi)
    return float(np.mean(inside)), float(np.mean(hi - lo))


def persist_metrics(path: Path, metrics: dict) -> None:
    path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def load_metrics(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def classify_hour(median: float, upper: float, threshold: float) -> str:
    if median <= threshold and upper <= threshold * 1.35:
        return "safe"
    if median <= threshold:
        return "caution"
    if median <= threshold * 1.6:
        return "caution"
    return "avoid"


def find_windows(hours: list[dict], threshold: float, kind: str) -> list[dict]:
    usable = []
    for item in hours:
        status = item["status"]
        if kind == "outdoor":
            ok = status in {"safe", "caution"} and item["pm25"] <= threshold * 1.15
        else:
            ok = item["pm25"] <= threshold
        usable.append(ok)

    windows = []
    start = None
    for i, ok in enumerate(usable + [False]):
        if ok and start is None:
            start = i
        elif not ok and start is not None:
            end = i - 1
            length = end - start + 1
            if length >= 2:
                chunk = hours[start : end + 1]
                mean_pm = float(np.mean([h["pm25"] for h in chunk]))
                max_upper = float(np.max([h["upper"] for h in chunk]))
                windows.append(
                    {
                        "start": chunk[0]["time"],
                        "end": chunk[-1]["time"],
                        "start_label": chunk[0]["day_label"],
                        "end_label": chunk[-1]["day_label"],
                        "hours": length,
                        "mean_pm25": round(mean_pm, 1),
                        "max_upper": round(max_upper, 1),
                        "kind": kind,
                    }
                )
            start = None
    windows.sort(key=lambda w: (w["mean_pm25"], -w["hours"]))
    return windows[:3]


def explain_forecast(city_id: str, profile_id: str, hours: list[dict], weather_now: dict) -> str:
    profile = PROFILES[profile_id]
    city = CITIES[city_id]
    threshold = profile["threshold"]
    pm_now = hours[0]["pm25"] if hours else None
    best = min(hours, key=lambda h: h["pm25"]) if hours else None
    worst = max(hours, key=lambda h: h["pm25"]) if hours else None
    inversion = weather_now.get("inversion_180")
    blh = weather_now.get("boundary_layer_height")
    wind = weather_now.get("wind_speed_10m")
    winds = [h.get("wind") for h in hours if h.get("wind") is not None]
    later_wind = float(np.mean(winds[-6:])) if len(winds) >= 6 else None

    bits = []
    bits.append(
        f"For {profile['label'].lower()} use in {city['name']}, the planning line is {threshold:.0f} ug/m3."
    )
    if inversion is not None and inversion > 0.4:
        bits.append(
            f"Air at 180 m is {inversion:.1f} C warmer than at the surface, a temperature inversion that traps pollution."
        )
    elif blh is not None and blh < 250:
        bits.append(
            f"The mixed layer is only about {blh:.0f} m deep, so emissions stay close to the ground."
        )
    if wind is not None and wind < 8:
        bits.append(f"Wind is light near {wind:.0f} km/h, which slows dispersal.")
    if later_wind is not None and wind is not None and later_wind > wind + 4:
        bits.append("Wind is forecast to pick up later, which is one reason some later hours look cleaner.")
    if best and worst:
        bits.append(
            f"The model median is lowest near {best['label']} ({best['pm25']:.0f} ug/m3) and highest near {worst['label']} ({worst['pm25']:.0f} ug/m3)."
        )
    safe_n = sum(1 for h in hours if h["status"] == "safe")
    under_n = sum(1 for h in hours if h["pm25"] <= profile["threshold"])
    if safe_n:
        bits.append(
            f"{safe_n} of the next 24 hours look safe on both the median forecast and the calibrated upper bound."
        )
    elif under_n:
        bits.append(
            f"{under_n} hours have a median under your line, but the calibrated upper bound is still wide, so treat those hours as usable with caution."
        )
    else:
        bits.append(
            "No hour in the next day keeps the median under your line. Prefer the least-bad hours and keep exposure short."
        )
    bits.append("This is a planning aid, not medical advice.")
    return " ".join(bits)


def aqi_band(pm25: float) -> dict:
    if pm25 <= 12:
        return {"label": "Good", "tone": "good"}
    if pm25 <= 35:
        return {"label": "Moderate", "tone": "moderate"}
    if pm25 <= 55:
        return {"label": "Unhealthy for sensitive groups", "tone": "sensitive"}
    if pm25 <= 150:
        return {"label": "Unhealthy", "tone": "unhealthy"}
    return {"label": "Very unhealthy", "tone": "hazard"}
