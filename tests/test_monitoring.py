"""Тесты мониторинга дрейфа и сегментного quality gate."""

import pytest

from src.data import clean, generate
from src.evaluate import segment_gate_failures, segment_quality
from src.monitoring.drift import build_report, summarize


def test_segment_gate_fails_on_large_degraded_segment():
    """Gate должен падать, если в сегменте больше 200 объектов ROC-AUC ниже порога."""
    rows = [
        {"slice": "contract_type", "segment": "month-to-month", "n": 500, "roc_auc": 0.78, "delta": 0.0},
        {"slice": "internet_service", "segment": "fiber", "n": 350, "roc_auc": 0.65, "delta": -0.13},
        # Маленький сегмент (n <= 200) не должен ронять gate
        {"slice": "internet_service", "segment": "none", "n": 150, "roc_auc": 0.55, "delta": -0.23},
    ]

    failures = segment_gate_failures(rows, min_auc=0.70, min_size=200)
    assert len(failures) == 1
    assert failures[0]["segment"] == "fiber"


def test_segment_gate_passes_when_all_large_segments_ok():
    rows = [
        {"slice": "contract_type", "segment": "month-to-month", "n": 500, "roc_auc": 0.78, "delta": 0.0},
        {"slice": "internet_service", "segment": "fiber", "n": 350, "roc_auc": 0.74, "delta": -0.04},
    ]
    assert segment_gate_failures(rows, min_auc=0.70, min_size=200) == []


def test_segment_quality_computes_all_three_slices(trained_pipeline, raw_df, cols):
    df = clean(raw_df)
    overall, rows = segment_quality(trained_pipeline, df, cols)

    assert 0.5 < overall <= 1.0
    slices_present = {r["slice"] for r in rows}
    assert slices_present == {"contract_type", "internet_service", "tenure_bucket"}
    # segment_quality не должен менять исходный DataFrame на месте
    assert "_proba" not in df.columns


@pytest.mark.slow
def test_drift_report_detects_drift_and_passes_sanity_check(cols):
    ref = clean(generate(n=1500, seed=1, drift=False))
    same = clean(generate(n=1500, seed=2, drift=False))
    drifted = clean(generate(n=1500, seed=3, drift=True))

    # На данных из того же распределения дрейфа быть не должно
    same_summary = summarize(build_report(ref, same, cols))
    assert same_summary["dataset_drift"] is False
    assert same_summary["n_drifted_columns"] == 0

    # На данных с --drift должны обнаружиться конкретные дрейфующие признаки
    drift_summary = summarize(build_report(ref, drifted, cols))
    assert drift_summary["n_drifted_columns"] > 0
    assert "monthly_charges" in drift_summary["drifted_columns"]
    assert "num_support_calls" in drift_summary["drifted_columns"]
