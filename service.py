"""Daily electricity-price forecast. Train offline, serve a versioned JSON artifact."""
import hashlib, json, os, sys, time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, FiniteFloat

SHA = "baaf914c8c59f202cabdccd63b0ae7c17bde9318e5afd0f342374f03853e4dbc"
app = FastAPI(title="Daily electricity price forecast")
stats = {"predictions": 0, "outside_training_range": 0, "compute_ms_total": 0.0}


def features(history, day):
    angle = day.weekday() * 2 * np.pi / 7
    return np.array([*history, np.mean(history), np.std(history), np.sin(angle), np.cos(angle)])


def daily(path):
    df = pd.read_csv(path, usecols=["date", "HE", "DA_60min_LMP"])
    df.date = pd.to_datetime(df.date, format="%Y-%m-%d")
    if df.isna().any().any() or not np.isfinite(df.DA_60min_LMP).all() or not df.HE.between(1, 24).all():
        raise ValueError("Invalid input")
    hourly = df.groupby(["date", "HE"]).DA_60min_LMP.mean()
    values = hourly.groupby(level=0).mean().sort_index()
    if not values.index.equals(pd.date_range(values.index.min(), values.index.max())):
        raise ValueError("Missing calendar day")
    return values.iloc[:-1]  # The fixed source ends on a partial day.


def train(path):
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if digest != SHA:
        raise ValueError("Expected the documented snapshot; review new data before retraining")
    s = daily(path)
    x = np.vstack([features(s.values[i-7:i], s.index[i]) for i in range(7, len(s))])
    y = s.values[7:]
    xt, yt = x[:-60], y[:-60]
    mu, sd = xt.mean(axis=0), xt.std(axis=0)
    z = (xt - mu) / sd
    weights = np.linalg.solve(z.T @ z + 10 * np.eye(z.shape[1]), z.T @ (yt - yt.mean()))
    model = dict(mean=mu.tolist(), scale=sd.tolist(), weights=weights.tolist(), bias=float(yt.mean()),
                 low=float(s.iloc[:-60].min()), high=float(s.iloc[:-60].max()),
                 trained_through=str(s.index[-61].date()), source_sha=digest)
    version = hashlib.sha256(json.dumps(model, sort_keys=True).encode()).hexdigest()[:12]
    model["version"] = version
    preds = {"ridge": np.array([estimate(model, row) for row in x[-60:]]),
             "yesterday": x[-60:, 6], "last_week": x[-60:, 0]}
    results = {"version": version, "train_examples": len(yt), "test_days": 60,
               "first_test": str(s.index[-60].date()), "last_test": str(s.index[-1].date())}
    for name, p in preds.items():
        err = p - y[-60:]
        results[name] = dict(mae=float(abs(err).mean()), rmse=float(np.sqrt(np.mean(err**2))))
    Path("models").mkdir(exist_ok=True)
    for path, obj in [(f"models/{version}.json", model), ("evaluation.json", results)]:
        Path(path).write_text(json.dumps(obj, indent=2)+"\n")
    Path("active.txt").write_text(version+"\n")
    print(results)


def estimate(model, row):
    return float((row - model["mean"]) / model["scale"] @ model["weights"] + model["bias"])


def current():
    version = os.getenv("MODEL_VERSION") or Path("active.txt").read_text().strip()
    return json.loads(Path(f"models/{version}.json").read_text())


class Window(BaseModel):
    last_day: date
    prices: list[FiniteFloat] = Field(min_length=7, max_length=7)


@app.get("/health")
def health():
    return {"version": current()["version"]}


@app.get("/metrics")
def metrics():
    return stats


@app.post("/forecast")
def forecast(window: Window):
    start = time.perf_counter()
    model = current()
    if window.last_day < date.fromisoformat(model["trained_through"]) or window.last_day == date.max:
        raise HTTPException(422, "Use a date at or after training and before the last possible date")
    tomorrow = window.last_day + timedelta(days=1)
    outside = min(window.prices) < model["low"] or max(window.prices) > model["high"]
    value = estimate(model, features(window.prices, tomorrow))
    if not np.isfinite(value):
        raise HTTPException(422, "Invalid price scale")
    stats["predictions"] += 1
    stats["outside_training_range"] += int(outside)
    stats["compute_ms_total"] += 1000 * (time.perf_counter() - start)
    return {"day": tomorrow, "usd_per_mwh": value, "outside_training_range": outside, "version": model["version"]}


if __name__ == "__main__":
    train(sys.argv[1])
