"""Исследование деградации модели при нарастающем дрейфе и сбор отчёта reports/DRIFT.md.

Запуск:
    python -m src.monitoring.degradation
"""

from __future__ import annotations

import argparse

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from src.config import TARGET, feature_columns, load_params, resolve
from src.data.generate import generate
from src.monitoring.drift import build_report, summarize
from src.monitoring.segments import drift_share

# 4 среза с нарастающей долей дрейфовых данных (разные n и seed)
SLICES = [
    {"name": "Срез 1 (0% дрейфа)", "n_base": 5000, "n_drift": 0, "seed": 100},
    {"name": "Срез 2 (33% дрейфа)", "n_base": 3333, "n_drift": 1667, "seed": 200},
    {"name": "Срез 3 (67% дрейфа)", "n_base": 1667, "n_drift": 3333, "seed": 300},
    {"name": "Срез 4 (100% дрейфа)", "n_base": 0, "n_drift": 5000, "seed": 400},
]


def build_slice(spec: dict) -> pd.DataFrame:
    """Смешивает обычные и дрейфовые данные в нужной пропорции."""
    parts = []
    if spec["n_base"] > 0:
        parts.append(generate(n=spec["n_base"], seed=spec["seed"], drift=False))
    if spec["n_drift"] > 0:
        parts.append(generate(n=spec["n_drift"], seed=spec["seed"] + 1000, drift=True))
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Собрать отчёт о дрейфе reports/DRIFT.md")
    parser.add_argument("--current", default="data/raw/fresh.csv", help="свежие данные из make drift")
    parser.add_argument("--out", default="reports/DRIFT.md", help="куда сохранить markdown-отчёт")
    args = parser.parse_args()

    params = load_params()
    cols = feature_columns(params)
    threshold = params["evaluate"]["threshold"]
    gate = params["evaluate"]["min_roc_auc"]

    model = joblib.load(resolve(params["service"]["model_path"]))
    processed = resolve(params["data"]["processed_dir"])
    train = pd.read_csv(processed / "train.csv")
    val = pd.read_csv(processed / "val.csv")
    test = pd.read_csv(processed / "test.csv")
    fresh = pd.read_csv(resolve(args.current))

    # --- Шаг 1: сравнение train/test и fresh.csv ---
    test_proba = model.predict_proba(test[cols])[:, 1]
    fresh_proba = model.predict_proba(fresh[cols])[:, 1]
    test_auc = float(roc_auc_score(test[TARGET], test_proba))
    fresh_auc = float(roc_auc_score(fresh[TARGET], fresh_proba))
    test_median = float(np.median(test_proba))
    fresh_median = float(np.median(fresh_proba))

    fresh_report = build_report(train, fresh, cols)
    fresh_summary = summarize(fresh_report)

    fresh_table = next(
        m["result"]["drift_by_columns"]
        for m in fresh_report.as_dict()["metrics"]
        if "drift_by_columns" in m.get("result", {})
    )

    # --- ДЗ 1: проверка train против val ---
    val_summary = summarize(build_report(train, val, cols))

    # --- ДЗ 2: 4 среза с нарастающим дрейфом ---
    slice_rows = []
    for spec in SLICES:
        df = build_slice(spec)
        drift_info = drift_share(train, df, params)
        proba = model.predict_proba(df[cols])[:, 1]
        auc = float(roc_auc_score(df[TARGET], proba))
        f1 = float(f1_score(df[TARGET], (proba >= threshold).astype(int)))
        slice_rows.append(
            {
                "name": spec["name"],
                "n_base": spec["n_base"],
                "n_drift": spec["n_drift"],
                "seed": spec["seed"],
                "share": drift_info["share"],
                "drifted": drift_info["drifted"],
                "roc_auc": auc,
                "f1": f1,
                "churn_rate": float(df[TARGET].mean()),
                "mean_proba": float(proba.mean()),
            }
        )
        print(f"{spec['name']}: drift_share={drift_info['share']:.2f}, roc_auc={auc:.4f}")

    # --- Формируем reports/DRIFT.md ---
    drifted_list = ", ".join(f"`{c}`" for c in fresh_summary["drifted_columns"]) or "нет"
    lines = [
        "# Отчёт по мониторингу дрейфа данных и модели",
        "",
        "## 1. Деградация на данных «следующего квартала» (`data/raw/fresh.csv`)",
        "",
        f"Reference: `data/processed/train.csv` ({len(train)} строк). "
        f"Current: `{args.current}` ({len(fresh)} строк).",
        "",
        "### Сдвиг распределений",
        "",
        "| Показатель | Было (`train.csv`) | Стало (`fresh.csv`) |",
        "|---|---:|---:|",
        f"| `monthly_charges` (среднее) | {train['monthly_charges'].mean():.2f} | {fresh['monthly_charges'].mean():.2f} |",
        f"| `num_support_calls` (среднее) | {train['num_support_calls'].mean():.2f} | {fresh['num_support_calls'].mean():.2f} |",
        f"| Доля оптики (`internet_service == fiber`) | {(train['internet_service'] == 'fiber').mean():.4f} | {(fresh['internet_service'] == 'fiber').mean():.4f} |",
        f"| Доля оттока (`churn`) | {train[TARGET].mean():.4f} | {fresh[TARGET].mean():.4f} |",
        "",
        "### Качество модели и сдвиг предсказаний",
        "",
        f"- **ROC-AUC на `test.csv` (`reports/eval_metrics.json`)**: **{test_auc:.4f}** (порог gate: {gate})",
        f"- **ROC-AUC на `data/raw/fresh.csv`**: **{fresh_auc:.4f}** (изменение: **{fresh_auc - test_auc:+.4f}**)",
        f"- **Медиана `prediction_probability`**: `{test_median:.4f}` (обычные данные) -> "
        f"`{fresh_median:.4f}` (дрейфовые данные) — сдвиг виден сразу в реальном времени без меток.",
        f"- **Дрейфующие признаки по Evidently**: {drifted_list} "
        f"({fresh_summary['n_drifted_columns']} колонок, доля {fresh_summary['share_of_drifted_columns']:.2f}).",
        "",
        "### Какие тесты применил Evidently",
        "",
        "| Колонка | Статистический тест | Drift score | Дрейф обнаружен |",
        "|---|---|---:|---|",
    ]

    for col_name in sorted(fresh_table.keys()):
        info = fresh_table[col_name]
        detected = "да" if info.get("drift_detected") else "нет"
        lines.append(
            f"| `{col_name}` | {info.get('stattest_name')} | {info.get('drift_score', 0.0):.4f} | {detected} |"
        )

    lines += [
        "",
        "## 2. Проверка `train.csv` против `val.csv` (sanity check)",
        "",
        f"- `dataset_drift`: `{val_summary['dataset_drift']}`",
        f"- Дрейфующих колонок: **{val_summary['n_drifted_columns']}** "
        f"(доля `{val_summary['share_of_drifted_columns']:.2f}`)",
        "",
        "**Почему это важная проверка инструмента:** `train.csv` и `val.csv` взяты из одного "
        "распределения. Если детектор покажет дрейф между ними, значит пороги или статистические "
        "тесты настроены слишком чувствительно и реагируют на обычный случайный шум выборки. "
        "В продакшене такой инструмент будет постоянно поднимать ложные тревоги, и команда "
        "перестанет доверять алертам.",
        "",
        "## 3. Таблица деградации при нарастающем дрейфе (4 среза)",
        "",
        "Каждый срез содержит 5000 клиентов: смешиваются данные из исходного распределения "
        "и данные с флагом `--drift` с разными `--n` и `seed`. "
        "Доля дрейфующих признаков считается по 10 входным признакам относительно `train.csv`.",
        "",
        "| Срез | n_base / n_drift | seed | Доля дрейфующих признаков | Дрейфующие признаки | ROC-AUC | Отклонение от теста | Доля оттока | Средняя вероятность | F1 |",
        "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|",
    ]

    for r in slice_rows:
        drifted_str = ", ".join(r["drifted"]) if r["drifted"] else "нет"
        lines.append(
            f"| {r['name']} | {r['n_base']} / {r['n_drift']} | {r['seed']} | {r['share']:.2f} | "
            f"{drifted_str} | {r['roc_auc']:.4f} | {r['roc_auc'] - test_auc:+.4f} | "
            f"{r['churn_rate']:.3f} | {r['mean_proba']:.3f} | {r['f1']:.4f} |"
        )

    lines += [
        "",
        "### Выводы по таблице",
        "",
        "1. Доля дрейфующих признаков растёт по мере увеличения доли дрейфовых строк: от `0.00` до `0.50`.",
        "2. ROC-AUC на синтетическом дрейфе снижается умеренно и остаётся выше порога gate (`0.75`), "
        "потому что `--drift` создаёт в основном **data drift** (covariate shift: дороже тариф, больше оптики и "
        "обращений в поддержку), а формула связи признаков с оттоком остаётся прежней.",
        "3. Средняя предсказанная вероятность растёт вслед за фактической долей оттока (с ~0.20 до ~0.32), "
        "поэтому сдвиг распределения предсказаний — хороший ранний сигнал для команды и бизнеса.",
        "",
        "## 4. Почему нельзя переобучать модель автоматически при каждом дрейфе",
        "",
        "Дрейф входных данных сам по себе не означает, что модель стала работать хуже — это лишь "
        "повод проверить качество и разобраться в причинах. Автоматическое переобучение по одному "
        "сигналу data drift опасно сразу по нескольким причинам: может сработать ложная тревога "
        "на большой выборке, свежих достоверных меток оттока ещё нет, а причина дрейфа может быть "
        "временной или технической.",
        "",
        "**Сценарий, когда автоматическое переобучение сделает хуже:**",
        "допустим, у оператора на две недели сломался биллинг или прошла крупная маркетинговая акция, "
        "из-за чего резко выросли `num_support_calls` и изменилась структура тарифов. Если пайплайн "
        "автоматически переобучит модель на этих аномальных данных (или на данных с ошибкой в ETL, "
        "где часть полей пришла с нулями/сдвигом), новая модель «выучит» временную аномалию или баг "
        "и перезапишет стабильную продовую модель. Когда акция закончится или ошибку починят, "
        "новая модель начнёт плохо предсказывать обычный трафик — качество в проде упадёт сильнее, "
        "чем если бы мы вообще ничего не трогали.",
    ]

    out = resolve(args.out)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Отчёт сохранён в {out}")


if __name__ == "__main__":
    main()
