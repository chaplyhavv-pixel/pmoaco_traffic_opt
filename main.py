"""
Головна точка входу (CLI) програмного комплексу дослідження:
«Мурашиний алгоритм із прогнозуванням змін графа для багатокритеріальної оптимізації мережевого трафіку»

Приклади запуску:
  python main.py --mode quick       # Швидкий повний цикл (перевірка всіх 8 завдань за 1-2 хв)
  python main.py --mode full        # Повноцінне дослідження (20 seeds, 20-200 вузлів, усі графіки та GIF)
  python main.py --mode predict     # Лише П3: верифікація моделей прогнозування
  python main.py --mode scenarios   # Лише П5-П6: сценарії S1-S5
  python main.py --mode ablation    # Лише П7: абляційне дослідження + статистика
  python main.py --mode scale       # Лише П8: масштабованість 20, 50, 100, 200 вузлів
  python main.py --mode demo        # Лише П8: візуалізація топології, Парето та GIF
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
import time

from src.config import ExperimentConfig
from src.experiments.runner import (
    run_ablation_experiment,
    run_demo_visualization,
    run_prediction_benchmark,
    run_scalability_experiment,
    run_scenarios_experiment,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Дослідження P-MOACO для багатокритеріальної оптимізації мережевого трафіку"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Шлях до файлу конфігурації YAML (за замовчуванням config.yaml)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="quick",
        choices=["quick", "full", "predict", "scenarios", "ablation", "scale", "demo"],
        help="Режим запуску експериментів",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=None,
        help="Перевизначити кількість повторних запусків (seeds) для сценаріїв та абляції",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Каталог збереження результатів (перевизначає simulation.output_dir)",
    )
    parser.add_argument(
        "--no-gif",
        action="store_true",
        help="Вимкнути генерацію GIF-анімації (прискорює виконання)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = ExperimentConfig.from_yaml(args.config)
    if args.output:
        cfg.simulation.output_dir = args.output
    out_dir = Path(cfg.simulation.output_dir)

    t_start = time.perf_counter()
    print(f"=== Старт дослідження P-MOACO | Режим: {args.mode} | Вивід: {out_dir} ===")

    if args.mode == "quick":
        # Швидка перевірка всіх етапів П3–П8 для валідації розгортання
        q_cfg = deepcopy(cfg)
        q_cfg.simulation.n_nodes = 20
        q_cfg.simulation.n_flows = 22
        q_cfg.simulation.n_epochs = 75
        q_cfg.simulation.warmup_epochs = 20
        q_cfg.aco.n_ants = 12
        q_cfg.aco.n_iterations = 6
        n_seeds = args.seeds if args.seeds is not None else 3

        run_prediction_benchmark(q_cfg, out_dir)
        run_scenarios_experiment(q_cfg, out_dir, scenarios=["S1", "S2", "S3", "S4", "S5"], n_seeds=n_seeds)
        run_ablation_experiment(q_cfg, out_dir, scenarios=["S3", "S5"], n_seeds=n_seeds)
        run_scalability_experiment(q_cfg, out_dir, node_sizes=[20, 50, 100, 200], flow_ratios=[("K = 0.5*|V|", 0.5)], n_epochs=10)
        run_demo_visualization(q_cfg, out_dir, make_gif=(not args.no_gif))

    elif args.mode == "full":
        # Повноцінний науковий прогін для наповнення Розділу 3
        n_seeds = args.seeds if args.seeds is not None else 20
        run_prediction_benchmark(cfg, out_dir)
        run_scenarios_experiment(cfg, out_dir, scenarios=["S1", "S2", "S3", "S4", "S5"], n_seeds=n_seeds)
        run_ablation_experiment(cfg, out_dir, scenarios=["S3", "S4", "S5"], n_seeds=n_seeds)
        run_scalability_experiment(
            cfg, out_dir,
            node_sizes=[20, 50, 100, 200],
            flow_ratios=[("K = 0.5*|V|", 0.5), ("K = 1.0*|V|", 1.0)],
            n_epochs=18,
        )
        run_demo_visualization(cfg, out_dir, make_gif=(not args.no_gif))

    elif args.mode == "predict":
        run_prediction_benchmark(cfg, out_dir)

    elif args.mode == "scenarios":
        n_seeds = args.seeds if args.seeds is not None else 15
        run_scenarios_experiment(cfg, out_dir, n_seeds=n_seeds)

    elif args.mode == "ablation":
        n_seeds = args.seeds if args.seeds is not None else 15
        run_ablation_experiment(cfg, out_dir, n_seeds=n_seeds)

    elif args.mode == "scale":
        run_scalability_experiment(cfg, out_dir)

    elif args.mode == "demo":
        run_demo_visualization(cfg, out_dir, make_gif=(not args.no_gif))

    elapsed = time.perf_counter() - t_start
    print(f"\n=== Усі завдання режиму '{args.mode}' виконано за {elapsed:.1f} с ===")
    print(f"Таблиці CSV збережено в: {out_dir.resolve()}")
    print(f"Графіки PNG/SVG та GIF збережено в: {(out_dir / 'figures').resolve()}")


if __name__ == "__main__":
    main()
