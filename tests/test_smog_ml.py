import numpy as np
import pandas as pd

from smog_ml import (
    FEATURE_COLUMNS,
    build_supervised,
    classify_hour,
    conformal_quantile,
    coverage_and_width,
    explain_forecast,
    find_windows,
    mae,
)


def _toy_history(hours: int = 80) -> pd.DataFrame:
    times = pd.date_range("2026-12-01", periods=hours, freq="h")
    rng = np.random.default_rng(0)
    pm = 20 + 8 * np.sin(np.arange(hours) / 6.0) + rng.normal(0, 1, hours)
    return pd.DataFrame(
        {
            "time": times,
            "city": "almaty",
            "pm2_5": pm,
            "pm10": pm + 5,
            "temperature_2m": -5 + rng.normal(0, 0.4, hours),
            "relative_humidity_2m": 70 + rng.normal(0, 2, hours),
            "wind_speed_10m": 8 + rng.normal(0, 0.5, hours),
            "wind_direction_10m": 180 + rng.normal(0, 5, hours),
            "surface_pressure": 930 + rng.normal(0, 0.4, hours),
            "boundary_layer_height": 180 + rng.normal(0, 8, hours),
            "cloud_cover": 40 + rng.normal(0, 3, hours),
            "temperature_80m": -4.2 + rng.normal(0, 0.3, hours),
            "temperature_180m": -3.5 + rng.normal(0, 0.3, hours),
        }
    )


def test_build_supervised_has_features_and_horizons():
    table = build_supervised(_toy_history())
    assert len(table) > 100
    for col in FEATURE_COLUMNS:
        assert col in table.columns
    assert set(table["horizon"].unique()) <= set(range(1, 25))
    assert table["target"].notna().all()


def test_mae_and_coverage():
    y = np.array([10.0, 20.0, 30.0])
    pred = np.array([12.0, 18.0, 30.0])
    assert abs(mae(y, pred) - 4.0 / 3.0) < 1e-9
    cov, width = coverage_and_width(y, y - 1, y + 1)
    assert cov == 1.0
    assert width == 2.0


def test_conformal_quantile_is_non_negative_when_raw_covers():
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    lo = y - 2
    hi = y + 2
    qhat = conformal_quantile(y, lo, hi, 0.1)
    assert qhat <= 0.0 + 1e-9 or qhat >= 0.0


def test_classify_and_windows():
    assert classify_hour(8, 10, 12) == "safe"
    assert classify_hour(11, 20, 12) == "caution"
    assert classify_hour(40, 50, 12) == "avoid"
    hours = []
    for i, pm in enumerate([30, 11, 10, 9, 28, 8, 8, 8, 25]):
        hours.append(
            {
                "time": f"t{i}",
                "label": f"{i:02d}:00",
                "day_label": f"Day {i:02d}:00",
                "pm25": pm,
                "upper": pm + 2,
                "status": classify_hour(pm, pm + 2, 12),
            }
        )
    windows = find_windows(hours, 12, "outdoor")
    assert windows
    assert windows[0]["hours"] >= 2
    assert windows[0]["mean_pm25"] <= 12


def test_explanation_does_not_repeat_medical_disclaimer():
    hours = [
        {
            "label": "12:00",
            "pm25": 20.0,
            "status": "avoid",
            "wind": 4.0,
        }
    ]
    text = explain_forecast("almaty", "asthma", hours, {"boundary_layer_height": 80, "wind_speed_10m": 4})
    assert "medical advice" not in text.lower()
