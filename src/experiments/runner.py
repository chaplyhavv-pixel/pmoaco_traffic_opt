"""
Оркестратор обчислювальних експериментів (Практичні завдання 3, 5, 6, 7, 8):
  - П3: walk-forward верифікація моделей прогнозування (Persistence, Holt-Winters, HistGBM);
  - П5–П6: порівняння SP, DWR, MO-ACO, P-MOACO на сценаріях S1–S5;
  - П7: абляційне дослідження зі статистичними тестами Фрідмана, Вілкоксона та A_12;
  - П8: дослідження масштабованості на графах 20, 50, 100, 200 вузлів + візуалізація.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import time
import tracemalloc
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

from src.analysis.stats import run_statistical_comparison
from src.analysis.visualize import (
    plot_ablation_study,
    plot_pareto_front_3d,
    plot_prediction_benchmark,
    plot_scalability,
    plot_scenario_comparison,
    plot_time_series_panel,
    plot_topology_heatmap_and_gif,
)
from src.config import ExperimentConfig
from src.predictors.models import (
    BaseLinkPredictor,
    CorruptedPredictorWrapper,
    GradientBoostingLagPredictor,
    HoltWintersPredictor,
    PersistencePredictor,
)
from src.routers.baselines import (
    DynamicWeightedRouter,
    ShortestPathRouter,
    create_standard_moaco,
)
from src.routers.pmoaco import PredictiveMOACO
from src.simulator.network import DynamicNetworkSimulator, SimulationResult


def run_prediction_benchmark(cfg: ExperimentConfig, out_dir: Path) -> pd.DataFrame:
    """
    Практичне завдання 3: walk-forward перевірка точності (MAE, RMSE, NRMSE, sMAPE, PICP)
    та швидкості інференсу моделей Persistence, Holt-Winters і HistGradientBoosting.
    """
    print("\n=== [П3] Верифікація моделей прогнозування (Walk-Forward) ===")
    sim_cfg = deepcopy(cfg.simulation)
    sim_cfg.n_epochs = max(sim_cfg.n_epochs, 140)
    # Використовуємо сценарій S3 (періодичність + тренди) як інформативний бенчмарк
    sim = DynamicNetworkSimulator(sim_cfg, scenario="S3", seed=sim_cfg.base_seed)
    T = sim_cfg.n_epochs
    m = sim.topology.n_edges

    # Формуємо чисту екзогенну матрицю (T, m, 5)
    exog = np.zeros((T, m, 5), dtype=np.float64)
    exog[:, :, 0] = sim.cap_trace
    exog[:, :, 1] = sim.bg_trace
    exog[:, :, 2] = sim.delay_trace
    exog[:, :, 3] = sim.loss_trace
    exog[:, :, 4] = sim.avail_trace

    split_train = int(T * 0.45)  # Навчальний відрізок (не використовується для тестування!)
    H = cfg.prediction.horizon

    predictors: List[BaseLinkPredictor] = [
        PersistencePredictor(cfg.prediction),
        HoltWintersPredictor(cfg.prediction),
        GradientBoostingLagPredictor(cfg.prediction),
    ]

    records = []
    for pred in predictors:
        pred.reset(m)
        t_fit0 = time.perf_counter()
        pred.fit(exog[:split_train])
        fit_ms = (time.perf_counter() - t_fit0) * 1000.0

        # Прогрів онлайн-трекера похибки на кінці навчального відрізка
        for t in range(max(1, split_train - 10), split_train):
            pred.predict(exog[: t + 1])

        infer_times = []
        errs_by_h: Dict[int, List[np.ndarray]] = {h: [] for h in range(1, H + 1)}
        actuals_by_h: Dict[int, List[np.ndarray]] = {h: [] for h in range(1, H + 1)}
        picp_hits = []

        for t in range(split_train, T - H):
            t0 = time.perf_counter()
            fc = pred.predict(exog[: t + 1])
            infer_times.append((time.perf_counter() - t0) * 1000.0)

            for h in range(1, H + 1):
                # Оцінюємо ключові канали: пропускна здатність і фоновий трафік
                y_true = exog[t + h, :, :2]
                y_hat = np.stack([fc.capacity[h - 1], fc.background_traffic[h - 1]], axis=1)
                errs_by_h[h].append(y_true - y_hat)
                actuals_by_h[h].append(y_true)

                if h == 1:
                    sig = np.stack([fc.sigma_capacity, fc.sigma_background], axis=1)
                    in_band = np.abs(y_true - y_hat) <= 1.96 * sig
                    picp_hits.append(float(np.mean(in_band)))

        mean_inf = float(np.mean(infer_times))
        p99_inf = float(np.percentile(infer_times, 99))
        picp = float(np.mean(picp_hits)) if picp_hits else 0.0

        for h in range(1, H + 1):
            e_arr = np.concatenate(errs_by_h[h], axis=0)
            a_arr = np.concatenate(actuals_by_h[h], axis=0)
            mae = float(np.mean(np.abs(e_arr)))
            rmse = float(np.sqrt(np.mean(e_arr ** 2)))
            nrmse = float(rmse / (np.mean(np.abs(a_arr)) + 1e-6))
            smape = float(np.mean(2.0 * np.abs(e_arr) / (np.abs(a_arr) + np.abs(a_arr - e_arr) + 1e-6)) * 100.0)
            records.append(
                {
                    "model": pred.name,
                    "horizon": h,
                    "mae": mae,
                    "rmse": rmse,
                    "nrmse": nrmse,
                    "smape_pct": smape,
                    "picp_95": picp,
                    "fit_time_ms": fit_ms,
                    "infer_time_ms": mean_inf,
                    "infer_p99_ms": p99_inf,
                }
            )

    df = pd.DataFrame(records)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "prediction_benchmark.csv", index=False)
    plot_prediction_benchmark(df, out_dir / "figures")
    print(df.to_string(index=False))
    return df


def _build_main_routers(cfg: ExperimentConfig, scenario: str, seed: int):
    """Створює набір із 4 маршрутизаторів для порівняння на сценарії."""
    if scenario == "S5":
        # Сценарій S5: навмисне спотворення прогнозів для перевірки робастності γ_e(t)
        base_pred = HoltWintersPredictor(cfg.prediction)
        pred = CorruptedPredictorWrapper(
            base_pred, noise_std_frac=0.40, bias_frac=0.22, false_alarm_prob=0.14, seed=seed + 777
        )
    else:
        pred = HoltWintersPredictor(cfg.prediction)

    return [
        ShortestPathRouter(),
        DynamicWeightedRouter(weights=cfg.mcdm.admin_weights),
        create_standard_moaco(cfg.aco, cfg.prediction, cfg.mcdm),
        PredictiveMOACO(
            aco_cfg=cfg.aco,
            pred_cfg=cfg.prediction,
            mcdm_cfg=cfg.mcdm,
            predictor=pred,
            use_prediction=True,
            use_adaptive_evap=True,
            use_reliability=True,
            use_hysteresis=True,
            name="P-MOACO",
        ),
    ]


def run_scenarios_experiment(
    cfg: ExperimentConfig,
    out_dir: Path,
    scenarios: List[str] = ("S1", "S2", "S3", "S4", "S5"),
    n_seeds: int = 10,
    save_first_logs: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Практичні завдання 5 та 6: прогони за сценаріями S1–S5 із CRN та статистичним аналізом."""
    print(f"\n=== [П5–П6] Порівняння алгоритмів на сценаріях {list(scenarios)} (seeds={n_seeds}) ===")
    rows = []
    demo_results_by_scen: Dict[str, Dict[str, SimulationResult]] = {}

    for scen in scenarios:
        for s_idx in range(n_seeds):
            seed = cfg.simulation.base_seed + s_idx * 101
            sim = DynamicNetworkSimulator(cfg.simulation, scenario=scen, seed=seed)
            routers = _build_main_routers(cfg, scen, seed)

            for router in routers:
                res = sim.run(
                    router,
                    save_logs=(save_first_logs and s_idx == 0),
                    log_subdir=f"logs/{scen}",
                )
                row = {"scenario": scen, "router": router.name, "seed": seed}
                row.update(res.summary)
                rows.append(row)

                if s_idx == 0:
                    demo_results_by_scen.setdefault(scen, {})[router.name] = res

        print(f"  -> Завершено сценарій {scen}")

    raw_df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_df.to_csv(out_dir / "scenarios_raw.csv", index=False)

    metrics = [
        ("delay_mean_ms", True),
        ("delay_p95_ms", True),
        ("plr", True),
        ("mlu_mean", True),
        ("churn_flow", True),
        ("hypervolume", False),
        ("recovery_time_sec", True),
        ("comp_time_ms", True),
    ]
    summary_df, tests_df = run_statistical_comparison(raw_df, reference_method="P-MOACO", metrics=metrics)
    summary_df.to_csv(out_dir / "scenarios_summary.csv", index=False)
    tests_df.to_csv(out_dir / "scenarios_stat_tests.csv", index=False)

    fig_dir = out_dir / "figures"
    plot_scenario_comparison(raw_df, fig_dir)
    for scen, res_map in demo_results_by_scen.items():
        if scen in ("S3", "S4", "S5"):
            plot_time_series_panel(res_map, scen, fig_dir)

    return raw_df, summary_df, tests_df


def run_ablation_experiment(
    cfg: ExperimentConfig,
    out_dir: Path,
    scenarios: List[str] = ("S3", "S4", "S5"),
    n_seeds: int = 10,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Практичне завдання 7: абляційне дослідження внеску кожного нового механізму."""
    print(f"\n=== [П7] Абляційне дослідження на сценаріях {list(scenarios)} (seeds={n_seeds}) ===")
    rows = []

    for scen in scenarios:
        for s_idx in range(n_seeds):
            seed = cfg.simulation.base_seed + 500 + s_idx * 101
            sim = DynamicNetworkSimulator(cfg.simulation, scenario=scen, seed=seed)

            def _make_pred():
                base = HoltWintersPredictor(cfg.prediction)
                if scen == "S5":
                    return CorruptedPredictorWrapper(
                        base, noise_std_frac=0.45, bias_frac=0.25, false_alarm_prob=0.16, seed=seed + 999
                    )
                return base

            variants = [
                PredictiveMOACO(
                    cfg.aco, cfg.prediction, cfg.mcdm, _make_pred(),
                    use_prediction=True, use_adaptive_evap=True, use_reliability=True, use_hysteresis=True,
                    name="P-MOACO_Full",
                ),
                PredictiveMOACO(
                    cfg.aco, cfg.prediction, cfg.mcdm, _make_pred(),
                    use_prediction=False, use_adaptive_evap=False, use_reliability=False, use_hysteresis=True,
                    name="NoPred",
                ),
                PredictiveMOACO(
                    cfg.aco, cfg.prediction, cfg.mcdm, _make_pred(),
                    use_prediction=True, use_adaptive_evap=False, use_reliability=True, use_hysteresis=True,
                    name="NoAdaptEvap",
                ),
                PredictiveMOACO(
                    cfg.aco, cfg.prediction, cfg.mcdm, _make_pred(),
                    use_prediction=True, use_adaptive_evap=True, use_reliability=False, use_hysteresis=True,
                    name="NoReliability",
                ),
                PredictiveMOACO(
                    cfg.aco, cfg.prediction, cfg.mcdm, _make_pred(),
                    use_prediction=True, use_adaptive_evap=True, use_reliability=True, use_hysteresis=False,
                    name="NoHysteresis",
                ),
            ]

            for v_router in variants:
                res = sim.run(v_router, save_logs=False)
                row = {"scenario": scen, "router": v_router.name, "seed": seed}
                row.update(res.summary)
                rows.append(row)

        print(f"  -> Завершено абляцію для {scen}")

    raw_df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_df.to_csv(out_dir / "ablation_raw.csv", index=False)

    metrics = [
        ("delay_p95_ms", True),
        ("plr", True),
        ("mlu_mean", True),
        ("churn_flow", True),
        ("hypervolume", False),
    ]
    summary_df, tests_df = run_statistical_comparison(raw_df, reference_method="P-MOACO_Full", metrics=metrics)
    summary_df.to_csv(out_dir / "ablation_summary.csv", index=False)
    tests_df.to_csv(out_dir / "ablation_stat_tests.csv", index=False)
    plot_ablation_study(raw_df, out_dir / "figures")
    return raw_df, summary_df, tests_df


def run_scalability_experiment(
    cfg: ExperimentConfig,
    out_dir: Path,
    node_sizes: List[int] = (20, 50, 100, 200),
    flow_ratios: List[Tuple[str, float]] = (("K = 0.5*|V|", 0.5), ("K = 1.0*|V|", 1.0)),
    n_epochs: int = 18,
) -> pd.DataFrame:
    """
    Практичне завдання 8: дослідження масштабованості часу ітерації та пікової пам'яті RAM
    на графах із 20, 50, 100 і 200 вузлами та різною кількістю потоків.
    """
    print(f"\n=== [П8] Дослідження масштабованості на графах {list(node_sizes)} ===")
    records = []
    for n in node_sizes:
        for label, ratio in flow_ratios:
            k_flows = max(8, int(n * ratio))
            sc_sim_cfg = deepcopy(cfg.simulation)
            sc_sim_cfg.n_nodes = n
            sc_sim_cfg.n_flows = k_flows
            sc_sim_cfg.n_epochs = n_epochs
            sc_sim_cfg.warmup_epochs = 5
            sc_sim_cfg.micro_ticks_per_epoch = 6  # Прискорені мікрокроки (фокус на часі P-MOACO)

            sc_aco_cfg = deepcopy(cfg.aco)
            # Для 200 вузлів адаптуємо число кандидатних шляхів, зберігаючи незмінну колонію
            sc_aco_cfg.n_ants = min(cfg.aco.n_ants, 16)
            sc_aco_cfg.n_iterations = min(cfg.aco.n_iterations, 8)

            sim = DynamicNetworkSimulator(sc_sim_cfg, scenario="S3", seed=cfg.simulation.base_seed)
            router = PredictiveMOACO(
                sc_aco_cfg, cfg.prediction, cfg.mcdm, HoltWintersPredictor(cfg.prediction), name="P-MOACO"
            )

            tracemalloc.start()
            res = sim.run(router, save_logs=False)
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            rec = {
                "n_nodes": n,
                "n_edges": sim.topology.n_edges,
                "n_flows": k_flows,
                "flow_ratio_label": label,
                "comp_time_ms": res.summary["comp_time_ms"],
                "comp_time_p99_ms": res.summary["comp_time_p99_ms"],
                "peak_ram_mb": peak_bytes / (1024.0 * 1024.0),
                "mlu_mean": res.summary["mlu_mean"],
            }
            records.append(rec)
            print(
                f"  |V|={n:3d}, |E|={sim.topology.n_edges:4d}, K={k_flows:3d} -> "
                f"t_epoch={rec['comp_time_ms']:.1f} мс, RAM={rec['peak_ram_mb']:.2f} МБ"
            )

    df = pd.DataFrame(records)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "scalability.csv", index=False)
    plot_scalability(df, out_dir / "figures")
    return df


def run_demo_visualization(cfg: ExperimentConfig, out_dir: Path, make_gif: bool = True) -> None:
    """Генерує демонстраційну карту завантаження, 3D-фронт Парето та GIF-анімацію (S4)."""
    print("\n=== [П8] Генерація демонстраційних візуалізацій (PNG/SVG + GIF) ===")
    demo_cfg = deepcopy(cfg.simulation)
    demo_cfg.n_nodes = min(demo_cfg.n_nodes, 25)
    demo_cfg.n_flows = min(demo_cfg.n_flows, 30)
    sim = DynamicNetworkSimulator(demo_cfg, scenario="S4", seed=demo_cfg.base_seed)

    routers = _build_main_routers(cfg, "S4", demo_cfg.base_seed)
    res_map: Dict[str, SimulationResult] = {}
    for r in routers:
        res_map[r.name] = sim.run(r, save_logs=True, log_subdir="logs/demo_S4")

    fig_dir = out_dir / "figures"
    plot_time_series_panel(res_map, "S4_demo", fig_dir)
    pmoaco_res = res_map["P-MOACO"]
    plot_pareto_front_3d(pmoaco_res.pareto_snapshot, pmoaco_res.selected_snapshot, fig_dir, scenario="S4")
    plot_topology_heatmap_and_gif(sim.topology, pmoaco_res, fig_dir, make_gif=make_gif)
    print(f"  -> Візуалізації збережено в {fig_dir}")
