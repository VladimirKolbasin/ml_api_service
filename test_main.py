import pytest
from fastapi.testclient import TestClient
from main import app

client = TestClient(app)


def test_successful_classification(monkeypatch):
    """
    Проверка успешного ответа от /classify.
    Подменяем inference так, чтобы она всегда возвращала
    {"label": "positive", "score": 0.99}.
    """

    def mock_inference(text: str):
        return {"label": "positive", "score": 0.99}

    # Добавляем фиктивный cache_info с hits
    mock_inference.cache_info = lambda: type("obj", (), {"hits": 1})()

    monkeypatch.setattr("main.inference", mock_inference)

    response = client.post("/classify", json={"text": "Great job!"})
    assert response.status_code == 200
    data = response.json()
    assert data["label"] == "positive"
    assert data["score"] == 0.99
    assert data["cached"] is False


def test_api_error(monkeypatch):
    """
    Проверка обработки ошибки в /classify.
    Подменяем inference так, чтобы она всегда выбрасывала Exception.
    """

    def mock_inference(text: str):
        raise Exception("API failure")

    # Добавляем фиктивный cache_info
    mock_inference.cache_info = lambda: type("obj", (), {"hits": 0})()

    monkeypatch.setattr("main.inference", mock_inference)

    response = client.post("/classify", json={"text": "Bad input"})
    assert response.status_code == 500
    assert response.json()["detail"] == "API failure"


def test_health_ok(monkeypatch):
    """
    Проверка успешного ответа от /health.
    Подменяем get_client так, чтобы он не выбрасывал ошибок.
    """

    class DummyClient:
        pass

    monkeypatch.setattr("main.get_client", lambda: DummyClient())

    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["token_loaded"] is True


def test_health_error(monkeypatch):
    """
    Проверка обработки ошибки в /health.
    Подменяем get_client так, чтобы он выбрасывал Exception.
    """

    def mock_get_client():
        raise Exception("Token missing")

    monkeypatch.setattr("main.get_client", mock_get_client)

    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "error"
    assert "Token missing" in data["detail"]


def test_cache_behavior():
    """
    Проверка работы кеша lru_cache:
    - Первый вызов -> cached=False
    - Второй вызов -> cached=True
    """

    text = "Cache test text"

    # Первый запрос
    response1 = client.post("/classify", json={"text": text})
    assert response1.status_code == 200
    data1 = response1.json()
    assert data1["cached"] is False

    # Второй запрос с тем же текстом
    response2 = client.post("/classify", json={"text": text})
    assert response2.status_code == 200
    data2 = response2.json()
    assert data2["cached"] is True
    # Результат должен совпадать по метке
    assert data2["label"] == data1["label"]