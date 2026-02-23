# MLOps Engineering Internship Technical Assessment

## Setup Instructions

```bash
pip install -r requirements.txt
```

## Local Execution Instructions

```bash
python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
```

## Docker Instructions

```bash
# Build the Docker image
docker build -t mlops-task .

# Run the container
docker run --rm mlops-task
```

## Expected Output

`metrics.json` structure:

```json
{
  "version": "v1",
  "rows_processed": 10000,
  "metric": "signal_rate",
  "value": 0.4990,
  "latency_ms": 127,
  "seed": 42,
  "status": "success"
}
```

Error output format:

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Description of what went wrong"
}
```

Rolling-window handling:

- `rolling_mean` uses `min_periods=window`.
- For the first `window-1` rows, rolling mean is `NaN`, so `close > rolling_mean` evaluates to false and `signal=0`.

## Dependencies

- numpy
- pandas
- PyYAML
