from fastapi.testclient import TestClient

from src.api.main import create_app


def test_health_ok():
    app = create_app()
    client = TestClient(app)
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert "enabled_modules" in data

