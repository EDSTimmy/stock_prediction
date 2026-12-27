"""FastAPI 核心接口集成冒烟测试。"""

from __future__ import annotations

from backend.main import app
from fastapi.testclient import TestClient

client = TestClient(app)


def test_health_and_system_status() -> None:
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    st = client.get("/api/system/status")
    assert st.status_code == 200
    body = st.json()
    assert "cuda_available" in body
    assert "stock_count" in body
    assert "model_count" in body


def test_data_search_and_list() -> None:
    r = client.get("/api/data/search?q=茅台")
    assert r.status_code == 200
    items = r.json()["items"]
    assert any(it["code"] == "600519" for it in items)

    lst = client.get("/api/data/stocks")
    assert lst.status_code == 200
    assert "items" in lst.json()


def test_models_endpoint() -> None:
    r = client.get("/api/models")
    assert r.status_code == 200
    assert "items" in r.json()
