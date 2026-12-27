#!/usr/bin/env python3
"""SmogWindow web app."""

from __future__ import annotations

from flask import Flask, jsonify, request, send_from_directory

from cities import CITIES, PROFILES
from forecast_service import ForecastService

app = Flask(__name__, static_folder="static", static_url_path="/static")
SERVICE = None


def get_service() -> ForecastService:
    global SERVICE
    if SERVICE is None:
        SERVICE = ForecastService()
    return SERVICE


@app.get("/")
def index():
    return send_from_directory("static", "index.html")


@app.get("/api/meta")
def meta():
    service = get_service()
    return jsonify(
        {
            "cities": [{"id": cid, **meta} for cid, meta in CITIES.items()],
            "profiles": [{"id": pid, **meta} for pid, meta in PROFILES.items()],
            "metrics": service.metrics,
        }
    )


@app.get("/api/forecast")
def forecast():
    city = request.args.get("city", "almaty")
    profile = request.args.get("profile", "asthma")
    try:
        payload = get_service().forecast(city, profile)
    except KeyError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": f"Forecast unavailable: {exc}"}), 503
    return jsonify(payload)


@app.get("/api/health")
def health():
    return jsonify({"ok": True})


if __name__ == "__main__":
    get_service()
    app.run(host="0.0.0.0", port=8765, debug=False)
