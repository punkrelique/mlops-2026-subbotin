"""Стадия evaluate: метрики на отложенном тесте и quality gate.
Запуск: python -m src.evaluate
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import auc, f1_score, precision_recall_curve, roc_auc_score, roc_curve

from src.config import TARGET, data_md5, feature_columns, load_params, resolve, update_data_stats
from src.logging_setup import setup_logging

log = setup_logging()

SLICES = ["contract_type", "internet_service", "tenure_bucket"]
TENURE_BINS = [0, 12, 24, float("inf")]
TENURE_LABELS = ["первый год (1-12)", "второй год (13-24)", "старожилы (25+)"]


def segment_quality(model, df: pd.DataFrame, cols: list[str]) -> tuple[float, list[dict]]:
    """Считает общий ROC-AUC и ROC-AUC отдельно по каждому сегменту."""
    data = df.copy()
    data["tenure_bucket"] = pd.cut(data["tenure_months"], bins=TENURE_BINS, labels=TENURE_LABELS)
    data["_proba"] = model.predict_proba(data[cols])[:, 1]
    overall = float(roc_auc_score(data[TARGET], data["_proba"]))

    rows = []
    for slice_col in SLICES:
        for segment, group in data.groupby(slice_col, observed=True):
            if group[TARGET].nunique() < 2:
                # в срезе только один класс — ROC-AUC не определён
                score = None
                delta = None
            else:
                score = float(roc_auc_score(group[TARGET], group["_proba"]))
                delta = score - overall

            rows.append(
                {
                    "slice": slice_col,
                    "segment": str(segment),
                    "n": int(len(group)),
                    "roc_auc": score,
                    "delta": delta,
                }
            )
    return overall, rows


def segment_gate_failures(rows: list[dict], min_auc: float, min_size: int) -> list[dict]:
    """Возвращает крупные сегменты (n > min_size), в которых ROC-AUC упал ниже порога."""
    failed_rows = []
    for row in rows:
        if row["n"] > min_size and row["roc_auc"] is not None and row["roc_auc"] < min_auc:
            failed_rows.append(row)
    return failed_rows


def main() -> None:
    params = load_params()
    d = params["data"]
    ev = params["evaluate"]
    gate = ev["min_roc_auc"]
    min_seg_auc = ev["min_roc_auc_segment"]
    min_seg_size = ev["min_segment_size"]
    threshold = ev["threshold"]
    model_path = resolve("models/model.joblib")

    log.info(f"Загружаю модель из {model_path}")
    model = joblib.load(model_path)
    processed_dir = resolve(d["processed_dir"])
    test_df = pd.read_csv(processed_dir / "test.csv")

    log.info(f"test: {len(test_df)} строк, {(test_df[TARGET] == 1).mean():.1%} оттока")
    cols = feature_columns(params)

    X_test = test_df[cols]
    y_test = test_df[TARGET]
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_pred_proba >= threshold).astype(int)

    roc_auc = roc_auc_score(y_test, y_pred_proba)
    f1 = f1_score(y_test, y_pred)
    precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
    pr_auc = auc(recall, precision)

    log.info(f"✅ ROC-AUC: {roc_auc:.4f}")
    log.info(f"✅ PR-AUC:  {pr_auc:.4f}")
    log.info(f"✅ F1:      {f1:.4f}")

    metrics = {
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "f1": float(f1),
    }
    reports_dir = Path(resolve("reports"))
    reports_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = reports_dir / "eval_metrics.json"

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    step = max(1, len(fpr) // 200)
    roc_path = reports_dir / "roc.json"
    with open(roc_path, "w", encoding="utf-8") as f:
        json.dump([{"fpr": float(a), "tpr": float(b)} for a, b in zip(fpr[::step], tpr[::step])], f)

    _, segments = segment_quality(model, test_df, cols)
    segments_path = reports_dir / "segment_metrics.json"
    segment_dict = {}
    for r in segments:
        segment_dict[f"{r['slice']}={r['segment']}"] = {"n": r["n"], "roc_auc": r["roc_auc"]}
    with open(segments_path, "w", encoding="utf-8") as f:
        json.dump(segment_dict, f, indent=2, ensure_ascii=False)

    stats_path = update_data_stats("eval", {"data_md5": data_md5(d["raw_path"])})
    log.info(f"Метрики сохранены в {metrics_path}, {segments_path} и {stats_path}")

    failed = False
    if metrics["roc_auc"] < gate:
        log.error("Общий ROC-AUC %.4f ниже порога %.4f", metrics["roc_auc"], gate)
        failed = True

    bad_segments = segment_gate_failures(segments, min_seg_auc, min_seg_size)
    for r in bad_segments:
        log.error(
            "ROC-AUC %.4f в сегменте %s=%s (n=%d > %d) ниже порога %.4f",
            r["roc_auc"],
            r["slice"],
            r["segment"],
            r["n"],
            min_seg_size,
            min_seg_auc,
        )
        failed = True

    if failed:
        log.error("Quality gate не пройден")
        sys.exit(1)


if __name__ == "__main__":
    main()
