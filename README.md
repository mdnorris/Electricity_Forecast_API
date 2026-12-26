# Next-day electricity price API

Predict the next day's mean day-ahead electricity price in USD/MWh from seven observed daily means. This historical simulation uses [Trading_Baselines](https://github.com/mdnorris/Trading_Baselines) and is not connected to a live market.

| Method | MAE | RMSE |
|---|---:|---:|
| Ridge regression | 3.81 | 5.14 |
| Yesterday's price | 4.26 | 5.55 |
| Same weekday last week | 6.16 | 7.86 |

The model reduced MAE by 10.7% against persistence on October 2 to November 30, 2021. This is not a trading return. The backtest assumes the previous day's price is available at each forecast origin. There is no evidence here about actual bid deadlines, fees or current markets.

## Run from this directory

Use Python 3.11. The trained artifact is included, so the API and tests do not require a source download.

```sh
python -m pip install -r requirements.txt pytest httpx
python -m pytest -q
python -m uvicorn service:app --port 8000
```

In another terminal:

```sh
curl -H 'Content-Type: application/json' -d '{"last_day":"2021-10-31","prices":[35,37,40,42,41,43,45]}' http://localhost:8000/forecast
curl http://localhost:8000/metrics
```

Supply seven consecutive calendar days, oldest first. The caller is responsible for the spacing. /health reports the model version. /metrics reports process-local counts, range exceptions and cumulative compute time; these reset on restart and do not measure predictive drift.

## Container

```sh
docker build -t price-forecast .
docker run --rm -p 127.0.0.1:8000:8000 price-forecast
```

## Rebuild and inspect

```sh
curl -fL https://raw.githubusercontent.com/mdnorris/Trading_Baselines/edf72ab7825a7d5bcc2de412c5039438b8e052a2/static_baseline.csv -o prices.csv
python service.py prices.csv
```

The fixed input is checksum-verified. Average within each local date and hour-ending label, then across labels. Repeated hours are pooled, missing hours are not imputed, and the incomplete final date is excluded. Seven lags, recent mean and standard deviation, and weekday sine/cosine features feed ridge regression with penalty 10. Scaling uses only 267 training examples. Weights remain fixed across 60 rolling one-day forecasts using actual prior prices.

The rebuild updates evaluation.json, models/ and active.txt. To roll back, retain the earlier JSON and set MODEL_VERSION to its filename stem before startup. For new data, review the checksum gate and incomplete-day handling first. Production would require a live feed, durable telemetry, access controls, latency testing, actuals reconciliation and a reviewed promotion process.
