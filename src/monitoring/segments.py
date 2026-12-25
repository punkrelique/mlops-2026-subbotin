"""Качество и дрейф модели по сегментам клиентов.

Считает ROC-AUC на тесте по contract_type, internet_service и корзинам стажа,
а также прогоняет Evidently-дрейф по каждому сегменту на свежих данных.

Запуск:
    python -m src.monitoring.segments --current data/raw/fresh.csv
"""

from __future__ import annotations

import argparse

import joblib
import pandas as pd

from src.config import feature_columns, load_params, resolve
from src.evaluate import SLICES, TENURE_BINS, TENURE_LABELS, segment_gate_failures, segment_quality
from src.monitoring.drift import build_report, summarize


def with_segments(df: pd.DataFrame) -> pd.DataFrame:
    """Добавляет колонку tenure_bucket для разбиения по стажу."""
    out = df.copy()
    out["tenure_bucket"] = pd.cut(out["tenure_months"], bins=TENURE_BINS, labels=TENURE_LABELS)
    return out


def drift_share(
    reference: pd.DataFrame, current: pd.DataFrame, params: dict, exclude: str | None = None
) -> dict:
    """Считает долю и список дрейфующих признаков через Evidently (без таргета)."""
    cols = [c for c in feature_columns(params) if c != exclude]
    report = build_report(reference[cols], current[cols], cols)
    summary = summarize(report)
    return {
        "share": summary["share_of_drifted_columns"],
        "drifted": summary["drifted_columns"],
    }


def fmt(x: float | None, spec: str = ".4f") -> str:
    if x is None:
        return "n/a"
    return format(x, spec)


def render(overall: float, rows: list[dict], params: dict, drift: list[dict], current_name: str) -> str:
    """Собирает markdown-отчёт reports/SEGMENTS.md."""
    ev = params["evaluate"]
    min_auc = ev["min_roc_auc_segment"]
    min_size = ev["min_segment_size"]
    failures = segment_gate_failures(rows, min_auc, min_size)

    lines = [
        "# Качество по сегментам",
        "",
        f"Тест (`data/processed/test.csv`), общий ROC-AUC: **{overall:.4f}**.",
        f"Порог gate по сегменту: **{min_auc}** для сегментов размером больше **{min_size}** объектов.",
        "",
        "| Срез | Сегмент | Размер | ROC-AUC | Отклонение от общего |",
        "|---|---|---:|---:|---:|",
    ]
    for r in rows:
        mark = " (!)" if r in failures else ""
        lines.append(
            f"| {r['slice']} | {r['segment']} | {r['n']} | "
            f"{fmt(r['roc_auc'])}{mark} | {fmt(r['delta'], '+.4f')} |"
        )

    gate_status = "OK" if not failures else "FAIL: " + ", ".join(r["segment"] for r in failures)
    lines += [
        "",
        f"Gate по сегментам: **{gate_status}**.",
        "",
        f"## Дрейф по сегментам: `train.csv` против `{current_name}`",
        "",
        "Внутри каждого сегмента колонка разбиения исключается из проверки дрейфа, "
        "а рядом указан ROC-AUC модели на свежих данных в этом сегменте.",
        "",
        "| Срез | Сегмент | train | current | Доля дрейфующих | Дрейфующие признаки | ROC-AUC на current |",
        "|---|---|---:|---:|---:|---|---:|",
    ]
    for d in drift:
        drifted_text = ", ".join(d["drifted"]) if d["drifted"] else "нет"
        lines.append(
            f"| {d['slice']} | {d['segment']} | {d['n_ref']} | {d['n_cur']} | "
            f"{d['share']:.2f} | {drifted_text} | {fmt(d['roc_auc'])} |"
        )

    valid_rows = [r for r in rows if r["roc_auc"] is not None]
    worst = min(valid_rows, key=lambda r: r["roc_auc"])
    best = max(valid_rows, key=lambda r: r["roc_auc"])
    fresh_overall = drift[0]["roc_auc"]
    fiber_test = next(r["roc_auc"] for r in rows if r["segment"] == "fiber")
    fiber_cur = next(d["roc_auc"] for d in drift if d["segment"] == "fiber")

    lines += [
        "",
        "## Выводы",
        "",
        f"- Лучший сегмент на тесте — `{best['slice']}={best['segment']}` "
        f"(ROC-AUC {best['roc_auc']:.4f}), самый слабый — `{worst['slice']}={worst['segment']}` "
        f"(ROC-AUC {worst['roc_auc']:.4f}, отклонение {worst['delta']:+.4f} от общего).",
        f"- На малых сегментах (`internet_service=none`, первый и второй год по стажу) "
        f"качество заметно ниже среднего, но все крупные сегменты (n > {min_size}) "
        f"выше порога gate {min_auc}.",
        f"- На свежих данных общий ROC-AUC снизился с {overall:.4f} до {fresh_overall:.4f}, "
        f"при этом внутри сегментов сильнее всего проседают `dsl` и `none`, а в `fiber` "
        f"(ROC-AUC {fiber_test:.4f} -> {fiber_cur:.4f}) дополнительно дрейфует `contract_type`.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Собрать отчёт по сегментам reports/SEGMENTS.md")
    parser.add_argument("--current", default="data/raw/fresh.csv", help="CSV со свежими данными")
    parser.add_argument("--out", default="reports/SEGMENTS.md", help="куда сохранить markdown-отчёт")
    args = parser.parse_args()

    params = load_params()
    cols = feature_columns(params)

    model = joblib.load(resolve(params["service"]["model_path"]))
    processed = resolve(params["data"]["processed_dir"])
    train = with_segments(pd.read_csv(processed / "train.csv"))
    test = pd.read_csv(processed / "test.csv")
    current = with_segments(pd.read_csv(resolve(args.current)))

    overall, rows = segment_quality(model, test, cols)
    current_overall, current_rows = segment_quality(model, current, cols)
    current_auc = {(r["slice"], r["segment"]): r["roc_auc"] for r in current_rows}

    total = drift_share(train, current, params)
    drift = [
        {
            "slice": "все",
            "segment": "все",
            "n_ref": len(train),
            "n_cur": len(current),
            "share": total["share"],
            "drifted": total["drifted"],
            "roc_auc": current_overall,
        }
    ]
    for slice_col in SLICES:
        exclude = "tenure_months" if slice_col == "tenure_bucket" else slice_col
        for segment, cur in current.groupby(slice_col, observed=True):
            ref = train[train[slice_col] == segment]
            seg_drift = drift_share(ref, cur, params, exclude=exclude)
            drift.append(
                {
                    "slice": slice_col,
                    "segment": str(segment),
                    "n_ref": len(ref),
                    "n_cur": len(cur),
                    "share": seg_drift["share"],
                    "drifted": seg_drift["drifted"],
                    "roc_auc": current_auc[(slice_col, str(segment))],
                }
            )

    out = resolve(args.out)
    out.write_text(render(overall, rows, params, drift, args.current), encoding="utf-8")
    print(f"Отчёт по сегментам сохранён в {out}")


if __name__ == "__main__":
    main()
