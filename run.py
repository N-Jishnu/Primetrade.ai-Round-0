import argparse
import io
import json
import logging
import os
import sys
import time

import numpy as np
import pandas as pd
import yaml
from pandas.errors import EmptyDataError, ParserError


DEFAULT_VERSION = "v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Mini MLOps batch pipeline")
    parser.add_argument("--input", required=True, help="Path to input CSV file")
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    parser.add_argument("--output", required=True, help="Path to output metrics JSON")
    parser.add_argument("--log-file", required=True, help="Path to execution log file")
    return parser.parse_args()


def setup_logger(log_file: str) -> logging.Logger:
    log_dir = os.path.dirname(os.path.abspath(log_file))
    os.makedirs(log_dir, exist_ok=True)

    logger = logging.getLogger("mlops_task")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    file_handler = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    formatter = logging.Formatter(
        "%(asctime)s - %(levelname)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.propagate = False
    return logger


def write_json(path: str, payload: dict) -> None:
    output_dir = os.path.dirname(os.path.abspath(path))
    os.makedirs(output_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def load_config(config_path: str) -> dict:
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if not isinstance(config, dict):
        raise ValueError("Invalid configuration file structure: expected a YAML mapping")

    required_keys = ["seed", "window", "version"]
    missing = [k for k in required_keys if k not in config]
    if missing:
        raise ValueError(f"Invalid configuration file structure: missing keys {missing}")

    if not isinstance(config["seed"], int):
        raise ValueError("Invalid configuration: 'seed' must be an integer")
    if not isinstance(config["window"], int) or config["window"] <= 0:
        raise ValueError("Invalid configuration: 'window' must be a positive integer")
    if not isinstance(config["version"], str) or not config["version"].strip():
        raise ValueError("Invalid configuration: 'version' must be a non-empty string")

    return config


def load_data(csv_path: str) -> pd.DataFrame:
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Missing input file: {csv_path}")

    try:
        with open(csv_path, "r", encoding="utf-8"):
            pass
    except OSError as exc:
        raise OSError(f"Input file is not readable: {csv_path}") from exc

    try:
        df = pd.read_csv(csv_path)
    except EmptyDataError as exc:
        raise ValueError("Empty input file") from exc
    except ParserError as exc:
        raise ValueError("Invalid CSV file format") from exc
    except UnicodeDecodeError as exc:
        raise ValueError("Invalid CSV encoding") from exc
    except Exception as exc:
        raise ValueError("Invalid CSV file format") from exc

    if "close" not in df.columns and len(df.columns) == 1:
        single_col = str(df.columns[0])
        if "," in single_col:
            try:
                with open(csv_path, "r", encoding="utf-8") as f:
                    normalized_lines = [line.strip().strip('"') for line in f if line.strip()]
                df = pd.read_csv(io.StringIO("\n".join(normalized_lines)))
            except Exception as exc:
                raise ValueError("Invalid CSV file format") from exc

    if df.empty:
        raise ValueError("Empty input file")
    if "close" not in df.columns:
        raise ValueError("Missing required columns in the dataset: ['close']")

    return df


def run_job(args: argparse.Namespace) -> int:
    start = time.perf_counter()
    version = DEFAULT_VERSION
    logger = setup_logger(args.log_file)
    logger.info("Job started")

    try:
        config = load_config(args.config)
        version = config["version"]
        seed = config["seed"]
        window = config["window"]

        np.random.seed(seed)
        logger.info("Config loaded: seed=%s, window=%s, version=%s", seed, window, version)
        logger.info("Configuration verified")

        df = load_data(args.input)
        logger.info("Data loaded: %s rows", len(df))

        rolling_mean = df["close"].rolling(window=window, min_periods=window).mean()
        logger.info("Rolling mean calculated with window=%s", window)

        signals = (df["close"] > rolling_mean).astype(int)
        logger.info("Signals generated")

        rows_processed = int(len(df))
        signal_rate = float(round(signals.mean(), 4))
        latency_ms = int((time.perf_counter() - start) * 1000)

        metrics = {
            "version": version,
            "rows_processed": rows_processed,
            "metric": "signal_rate",
            "value": signal_rate,
            "latency_ms": latency_ms,
            "seed": seed,
            "status": "success",
        }

        write_json(args.output, metrics)
        logger.info("Metrics: signal_rate=%.4f, rows_processed=%s", signal_rate, rows_processed)
        logger.info("Job completed successfully in %sms", latency_ms)

        print(json.dumps(metrics))
        return 0
    except Exception as exc:
        latency_ms = int((time.perf_counter() - start) * 1000)
        error_payload = {
            "version": version,
            "status": "error",
            "error_message": str(exc),
        }
        try:
            write_json(args.output, error_payload)
        except Exception:
            pass

        logger.exception("Job failed in %sms: %s", latency_ms, str(exc))
        print(json.dumps(error_payload))
        return 1


def main() -> None:
    args = parse_args()
    exit_code = run_job(args)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
