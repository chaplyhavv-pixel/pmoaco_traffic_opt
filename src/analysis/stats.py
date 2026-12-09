"""
Модуль статистичного аналізу експериментів (Практичне завдання 7):
  - непараметричний критерій Фрідмана;
  - парний знаковий ранговий критерій Вілкоксона з поправкою Холма–Бонферроні;
  - непараметричний розмір ефекту Варги–Делані A_12;
  - 95% бутстреп-довірчі інтервали.
"""

from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon


def vargha_delaney_a12(x: np.ndarray, y: np.ndarray, lower_is_better: bool = True) -> float:
    """
    Обчислює непараметричний індекс Варги–Делані A_12 ∈ [0, 1]:
    ймовірність того, що алгоритм X перевершує алгоритм Y.
    Інтерпретація |A_12 - 0.5|:
      >= 0.06 — малий ефект; >= 0.14 — середній; >= 0.21 — великий ефект.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n1, n2 = len(x), len(y)
    if n1 == 0 or n2 == 0:
        return 0.5
    if lower_is_better:
        wins = np.sum(x[:, None] < y[None, :])
    else:
        wins = np.sum(x[:, None] > y[None, :])
    ties = np.sum(np.isclose(x[:, None], y[None, :], atol=1e-12))
    return float((wins + 0.5 * ties) / (n1 * n2))


def effect_size_label(a12: float) -> str:
    d = abs(a12 - 0.5)
    if d >= 0.21:
        return "large"
    if d >= 0.14:
        return "medium"
    if d >= 0.06:
        return "small"
    return "negligible"


def bootstrap_ci(
    values: np.ndarray,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float]:
    """Обчислює (1 - alpha) бутстреп-довірчий інтервал для середнього значення."""
    vals = np.asarray(values, dtype=np.float64)
    if len(vals) < 2:
        m = float(vals[0]) if len(vals) == 1 else 0.0
        return m, m
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = np.mean(vals[idx], axis=1)
    low = float(np.percentile(means, 100.0 * alpha / 2.0))
    high = float(np.percentile(means, 100.0 * (1.0 - alpha / 2.0)))
    return low, high


def holm_bonferroni_adjust(p_values: List[float]) -> List[float]:
    """Коригування p-значень для множинних порівнянь за методом Холма–Бонферроні."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    adjusted = [0.0] * m
    prev_adj = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, max(prev_adj, p * (m - rank)))
        adjusted[orig_idx] = adj
        prev_adj = adj
    return adjusted


def run_statistical_comparison(
    raw_df: pd.DataFrame,
    reference_method: str,
    metrics: List[Tuple[str, bool]],
    group_col: str = "router",
    seed_col: str = "seed",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Проводить повний непараметричний статистичний аналіз результатів серії прогонів.

    Параметри:
        raw_df: таблиця з колонками [scenario, router, seed, ...метрики].
        reference_method: назва еталонного алгоритму (наприклад, "P-MOACO").
        metrics: список кортежів (назва_метрики, lower_is_better).

    Повертає:
        summary_df: зведення (середнє, std, медіана, 95% CI) по методах і сценаріях;
        tests_df: результати Фрідмана, парного Вілкоксона (з поправкою Холма) та A_12.
    """
    summary_rows = []
    test_rows = []

    scenarios = sorted(raw_df["scenario"].unique()) if "scenario" in raw_df.columns else ["ALL"]

    for scen in scenarios:
        sub = raw_df[raw_df["scenario"] == scen] if "scenario" in raw_df.columns else raw_df
        methods = list(sub[group_col].unique())

        for metric, lower_better in metrics:
            if metric not in sub.columns:
                continue

            # 1. Описова статистика + 95% CI
            for meth in methods:
                vals = sub[sub[group_col] == meth][metric].dropna().to_numpy(dtype=np.float64)
                ci_l, ci_h = bootstrap_ci(vals)
                summary_rows.append(
                    {
                        "scenario": scen,
                        "method": meth,
                        "metric": metric,
                        "mean": float(np.mean(vals)),
                        "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                        "median": float(np.median(vals)),
                        "ci95_low": ci_l,
                        "ci95_high": ci_h,
                        "n_runs": len(vals),
                    }
                )

            # 2. Парна матриця (рядки — seeds, стовпці — методи)
            pivot = sub.pivot_table(index=seed_col, columns=group_col, values=metric, aggfunc="mean").dropna()
            if len(pivot) < 3 or reference_method not in pivot.columns:
                continue

            # Критерій Фрідмана (якщо >= 3 методів)
            friedman_p = np.nan
            if pivot.shape[1] >= 3:
                try:
                    _, friedman_p = friedmanchisquare(*[pivot[c].to_numpy() for c in pivot.columns])
                except ValueError:
                    friedman_p = 1.0

            # Парні порівняння reference_method проти кожного конкурента (Вілкоксон + A_12)
            others = [c for c in pivot.columns if c != reference_method]
            raw_pvals = []
            temp_records = []
            ref_vals = pivot[reference_method].to_numpy(dtype=np.float64)

            for other in others:
                oth_vals = pivot[other].to_numpy(dtype=np.float64)
                diff = ref_vals - oth_vals
                if np.allclose(diff, 0.0, atol=1e-12):
                    p_val = 1.0
                else:
                    try:
                        _, p_val = wilcoxon(ref_vals, oth_vals, zero_method="wilcox")
                    except ValueError:
                        p_val = 1.0
                a12 = vargha_delaney_a12(ref_vals, oth_vals, lower_is_better=lower_better)
                rel_improv_pct = (
                    (np.mean(oth_vals) - np.mean(ref_vals)) / max(abs(np.mean(oth_vals)), 1e-9) * 100.0
                    if lower_better
                    else (np.mean(ref_vals) - np.mean(oth_vals)) / max(abs(np.mean(oth_vals)), 1e-9) * 100.0
                )
                raw_pvals.append(float(p_val))
                temp_records.append(
                    {
                        "scenario": scen,
                        "metric": metric,
                        "reference": reference_method,
                        "compared_to": other,
                        "friedman_p": float(friedman_p) if not np.isnan(friedman_p) else np.nan,
                        "wilcoxon_p_raw": float(p_val),
                        "a12_effect": a12,
                        "effect_label": effect_size_label(a12),
                        "rel_improvement_pct": float(rel_improv_pct),
                    }
                )

            adj_pvals = holm_bonferroni_adjust(raw_pvals)
            for rec, p_adj in zip(temp_records, adj_pvals):
                rec["wilcoxon_p_holm"] = p_adj
                rec["significant_005"] = bool(p_adj < 0.05)
                test_rows.append(rec)

    return pd.DataFrame(summary_rows), pd.DataFrame(test_rows)
