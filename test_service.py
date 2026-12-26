import pytest
from fastapi.testclient import TestClient
from service import app, train

client = TestClient(app)


def test_prediction():
    req = {"prices": [35, 37, 40, 42, 41, 43, 45], "last_day": "2021-10-31"}
    result = client.post("/forecast", json=req).json()
    assert result["day"] == "2021-11-01"
    assert result["version"] == client.get("/health").json()["version"]
    assert isinstance(result["usd_per_mwh"], float)


@pytest.mark.parametrize("prices,day", [([1]*6, "2021-11-01"), ([1]*7, "2020-01-01"), ([1]*8, "2021-11-01")])
def test_bad_input(prices, day):
    assert client.post("/forecast", json={"prices": prices, "last_day": day}).status_code == 422


def test_range():
    before = client.get("/metrics").json()["outside_training_range"]
    assert client.post("/forecast", json={"prices": [1000]*7, "last_day": "2021-11-01"}).json()["outside_training_range"]
    assert client.get("/metrics").json()["outside_training_range"] == before + 1


def test_bad_snapshot(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("wrong")
    with pytest.raises(ValueError):
        train(path)
