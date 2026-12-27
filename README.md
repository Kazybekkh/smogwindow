# SmogWindow

Calibrated 24 hour PM2.5 forecasts that tell people when the air is actually usable for going outside or opening windows.

ForgeHacks December 2026, AI for Social Good track.

## Problem

In winter smog cities such as Almaty, Delhi, Lahore, and Ulaanbaatar, a single forecast number is not enough. People with asthma, parents, runners, and older residents need to know which hours look cleaner, and how sure that call is. Raw model output rarely shows uncertainty.

SmogWindow lets a user pick a city and a sensitivity profile. It forecasts hourly PM2.5 for the next 24 hours with calibrated intervals, then recommends outdoor and ventilation windows in plain language.

This is a planning aid. It is not medical advice.

## Run

```bash
python3 -m pip install -r requirements.txt
python3 scripts/fetch_and_train.py
python3 app.py
```

Then open http://127.0.0.1:8765

One command, if models are already trained:

```bash
bash run.sh
```

If a live Open-Meteo fetch fails, the app falls back to cached snapshots in `data/`.

## Machine learning approach

The model is not an API wrapper around a published AQI number.

1. Download hourly PM2.5 from the Open-Meteo Air Quality API and hourly weather from Open-Meteo, including wind, boundary layer height, and temperature at 2 m, 80 m, and 180 m.
2. Build supervised rows for horizons 1 to 24. Features include lagged PM2.5, rolling means, hour of day, target-hour weather, mixing height, and temperature inversion (`T180 - T2`).
3. Train three histogram gradient boosting models with quantile loss for the 10th, 50th, and 90th percentiles.
4. Calibrate the 10 to 90 band with conformalized quantile regression on a later time block, targeting 90 percent coverage.
5. Evaluate on a still later held-out time split against a persistence baseline (tomorrow looks like the latest observed hour).

Split: first 70 percent of origin times for training, next 15 percent for conformal calibration, last 15 percent for test. Metrics below are computed on that test split only.

## Evaluation

Held-out test set: 40,620 forecast rows (5 cities, horizons 1 to 24), last 15 percent of origin times after 20 Sep 2026 to 26 Dec 2026.

| Metric | Value |
| --- | --- |
| Model MAE | 22.415 µg/m³ |
| Persistence MAE | 31.537 µg/m³ |
| MAE skill vs persistence | 28.93 percent lower error |
| Raw 10 to 90 quantile coverage | 64.03 percent |
| Conformal 90 percent interval coverage | 87.78 percent |
| Mean conformal interval width | 79.015 µg/m³ |
| Conformal offset qhat | 16.221 µg/m³ |

City MAE on the same test split: Almaty 12.116 vs persistence 13.679; Delhi 43.050 vs 52.470; Lahore 35.953 vs 52.566; Ulaanbaatar 19.484 vs 36.786; London 1.470 vs 2.184.

At horizon 1, persistence is stronger (MAE 7.939 vs model 16.410). From horizon 3 onward the learned model beats persistence. Raw quantile bands under-cover; conformal calibration lifts coverage from 64.03 percent to 87.78 percent.

Persistence MAE is the error from repeating the origin-hour PM2.5 at every horizon. Coverage is the share of test targets that fall inside the conformal interval.

## Using the forecast

Each sensitivity profile has a planning line in µg/m³:

- Asthma: 10
- Child, older adult, runner: 12
- General: 15 (WHO 24 hour guideline)

A hour is marked safe when the median is under the line and the upper bound is not far above it. Windows are runs of at least two such hours. The explanation uses inversion, mixing height, wind, and the shape of the forecast.

## Limitations

- Open-Meteo air quality fields are model and reanalysis products, not a personal monitor on your street.
- Target-hour weather features use archived forecasts in training and the live weather forecast at runtime. Weather forecast error is not separately modeled.
- Profile lines are simplified planning thresholds, not clinical cutoffs.
- The app does not know indoor air, mask use, or a person's medical history.
- Coverage is measured on the historical test split. Future seasons can drift.

## Data attribution

Air quality and weather data come from [Open-Meteo](https://open-meteo.com/). Air quality fields are based on CAMS and related open datasets served by Open-Meteo. Please credit Open-Meteo if you reuse this project.

## Tests

```bash
python3 -m pytest -q
```
