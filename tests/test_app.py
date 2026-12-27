from pathlib import Path

from app import app


def test_health():
    client = app.test_client()
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.get_json()["ok"] is True


def test_index_served():
    client = app.test_client()
    res = client.get("/")
    assert res.status_code == 200
    assert b"SmogWindow" in res.data


def test_metrics_file_has_real_keys():
    path = Path("models/metrics.json")
    if not path.exists():
        return
    import json

    metrics = json.loads(path.read_text(encoding="utf-8"))
    for key in ["model_mae", "persistence_mae", "coverage_conformal", "n_test"]:
        assert key in metrics
    assert metrics["n_test"] > 0
    assert metrics["model_mae"] > 0
