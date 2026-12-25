"""Отчёт о дрейфе данных и таргета с помощью Evidently.

Запуск:
    python -m src.monitoring.drift --current data/raw/fresh.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.config import TARGET, feature_columns, load_params, resolve


def build_report(reference: pd.DataFrame, current: pd.DataFrame, columns: list[str]):
    """Строит отчёт по признакам и (если есть) по таргету."""
    from evidently import ColumnMapping
    from evidently.metric_preset import DataDriftPreset, TargetDriftPreset
    from evidently.report import Report

    has_target = TARGET in reference.columns and TARGET in current.columns
    presets = [DataDriftPreset()]
    if has_target:
        presets.append(TargetDriftPreset())

    keep = [c for c in columns if c in reference.columns and c in current.columns]
    if has_target:
        keep.append(TARGET)

    column_mapping = ColumnMapping(target=TARGET if has_target else None)
    report = Report(metrics=presets)
    report.run(
        reference_data=reference[keep],
        current_data=current[keep],
        column_mapping=column_mapping,
    )
    return report


def summarize(report) -> dict:
    """Достаём из отчёта то немногое, по чему принимается решение."""
    payload = report.as_dict()
    # В Evidently 0.4.40 DataDriftPreset создаёт две метрики:
    # DatasetDriftMetric (общая сводка) и DataDriftTable (детали по колонкам).
    result = payload["metrics"][0]["result"]
    for metric in payload["metrics"]:
        if "drift_by_columns" in metric.get("result", {}):
            result = metric["result"]
            break

    by_column = result.get("drift_by_columns", {})
    drifted = sorted(name for name, info in by_column.items() if info.get("drift_detected"))
    return {
        "dataset_drift": bool(result.get("dataset_drift", False)),
        "share_of_drifted_columns": float(result.get("share_of_drifted_columns", 0.0)),
        "n_drifted_columns": int(result.get("number_of_drifted_columns", 0)),
        "drifted_columns": drifted,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Проверить дрейф данных относительно train")
    parser.add_argument("--current", default="data/raw/fresh.csv", help="CSV с новыми данными")
    parser.add_argument("--reference", default=None, help="CSV для сравнения (по умолчанию train.csv)")
    parser.add_argument("--html", default="reports/drift.html", help="куда сохранить HTML-отчёт")
    parser.add_argument("--json", default="reports/drift.json", help="куда сохранить JSON-сводку")
    args = parser.parse_args()

    params = load_params()
    features = feature_columns(params)

    # Reference — всегда данные обучения, на которых училась модель
    if args.reference:
        reference_path = resolve(args.reference)
    else:
        reference_path = resolve(params["data"]["processed_dir"]) / "train.csv"

    reference_df = pd.read_csv(reference_path)
    current_df = pd.read_csv(resolve(args.current))

    report = build_report(reference_df, current_df, features)

    html_path = Path(resolve(args.html))
    html_path.parent.mkdir(parents=True, exist_ok=True)
    report.save_html(str(html_path))

    summary = summarize(report)
    json_path = Path(resolve(args.json))
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"dataset_drift={summary['dataset_drift']}, "
        f"drifted={summary['n_drifted_columns']} ({summary['share_of_drifted_columns']:.2%}), "
        f"columns={summary['drifted_columns']}"
    )


if __name__ == "__main__":
    main()
