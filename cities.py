"""City and sensitivity profile configuration for SmogWindow."""

CITIES = {
    "almaty": {
        "name": "Almaty",
        "country": "Kazakhstan",
        "lat": 43.2389,
        "lon": 76.8897,
        "tz": "Asia/Almaty",
        "flagship": True,
        "blurb": "Winter inversions trap coal and traffic smoke in the mountain basin.",
    },
    "delhi": {
        "name": "Delhi",
        "country": "India",
        "lat": 28.6139,
        "lon": 77.2090,
        "tz": "Asia/Kolkata",
        "flagship": False,
        "blurb": "Winter smog from traffic, industry, and regional burning.",
    },
    "lahore": {
        "name": "Lahore",
        "country": "Pakistan",
        "lat": 31.5204,
        "lon": 74.3587,
        "tz": "Asia/Karachi",
        "flagship": False,
        "blurb": "Seasonal smog often peaks overnight and on calm mornings.",
    },
    "ulaanbaatar": {
        "name": "Ulaanbaatar",
        "country": "Mongolia",
        "lat": 47.8864,
        "lon": 106.9057,
        "tz": "Asia/Ulaanbaatar",
        "flagship": False,
        "blurb": "Coal heating and valley inversions drive extreme winter PM2.5.",
    },
    "london": {
        "name": "London",
        "country": "United Kingdom",
        "lat": 51.5074,
        "lon": -0.1278,
        "tz": "Europe/London",
        "flagship": False,
        "blurb": "Cleaner contrast city. Still has traffic peaks and still air days.",
    },
}

PROFILES = {
    "asthma": {
        "label": "Asthma",
        "threshold": 10.0,
        "who": "Uses a stricter 10 ug/m3 planning line because irritated airways react sooner.",
    },
    "child": {
        "label": "Child",
        "threshold": 12.0,
        "who": "Children breathe more air per body weight, so the line is 12 ug/m3.",
    },
    "older": {
        "label": "Older adult",
        "threshold": 12.0,
        "who": "Older adults often have less reserve, so the line is 12 ug/m3.",
    },
    "runner": {
        "label": "Runner",
        "threshold": 12.0,
        "who": "Hard breathing raises the dose, so outdoor training uses 12 ug/m3.",
    },
    "general": {
        "label": "General",
        "threshold": 15.0,
        "who": "Uses the WHO 24 hour guideline of 15 ug/m3 as a planning line.",
    },
}

WEATHER_HOURLY = [
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "wind_direction_10m",
    "surface_pressure",
    "boundary_layer_height",
    "cloud_cover",
    "temperature_80m",
    "temperature_180m",
]

AQ_HOURLY = ["pm2_5", "pm10"]
