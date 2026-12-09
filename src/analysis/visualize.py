"""
Модуль генерації високоякісних статичних візуалізацій (PNG 300 DPI + SVG)
та анімованого GIF завантаження динамічної топології мережі (Практичне завдання 8).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional
import matplotlib
matplotlib.use("Agg")  # Безвіконний рендеринг для локального CLI та серверів
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
import seaborn as sns

from src.simulator.network import SimulationResult
from src.simulator.topology import NetworkTopology

# Налаштування академічного стилю графіків
sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
PALETTE = {
    "SP_OSPF": "#7F8C8D",
    "DWR_Reactive": "#E67E22",
    "MO-ACO": "#2980B9",
    "P-MOACO": "#16A085",
    "P-MOACO_Full": "#16A085",
    "NoPred": "#2980B9",
    "NoAdaptEvap": "#8E44AD",
    "NoReliability": "#C0392B",
    "NoHysteresis": "#D35400",
}


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def plot_prediction_benchmark(pred_df: pd.DataFrame, out_dir: Path) -> None:
    """Графік порівняння моделей прогнозування: NRMSE за горизонтами та час інференсу."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    sns.barplot(data=pred_df, x="horizon", y="nrmse", hue="model", ax=axes[0], palette="viridis")
    axes[0].set_title("Точність прогнозу (NRMSE) за горизонтом H")
    axes[0].set_xlabel("Горизонт прогнозування h (епохи)")
    axes[0].set_ylabel("Нормована RMSE (менше — краще)")
    axes[0].legend(title="Модель")

    lat_df = pred_df.groupby("model", as_index=False)["infer_time_ms"].mean()
    sns.barplot(data=lat_df, x="model", y="infer_time_ms", hue="model", dodge=False, ax=axes[1], palette="magma")
    if axes[1].get_legend() is not None:
        axes[1].get_legend().remove()
    axes[1].set_title("Середній час інференсу на одну епоху")
    axes[1].set_xlabel("Модель прогнозування")
    axes[1].set_ylabel("Час обчислення (мс)")
    for container in axes[1].containers:
        axes[1].bar_label(container, fmt="%.2f мс", padding=3)

    fig.tight_layout()
    _save_fig(fig, out_dir, "fig_prediction_benchmark")


def plot_scenario_comparison(raw_df: pd.DataFrame, out_dir: Path) -> None:
    """Зведена панель порівняння алгоритмів за ключовими метриками у сценаріях S1–S5."""
    metrics = [
        ("delay_p95_ms", "95-й перцентиль затримки (мс)"),
        ("plr", "Частка втрачених пакетів (PLR)"),
        ("mlu_mean", "Середнє макс. завантаження (MLU)"),
        ("churn_flow", "Частота перемаршрутизації (Churn)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0))
    axes_flat = axes.flatten()

    order_routers = [r for r in ["SP_OSPF", "DWR_Reactive", "MO-ACO", "P-MOACO"] if r in raw_df["router"].unique()]
    pal = {r: PALETTE.get(r, "#34495E") for r in order_routers}

    for ax, (col, ylabel) in zip(axes_flat, metrics):
        sns.barplot(
            data=raw_df,
            x="scenario",
            y=col,
            hue="router",
            hue_order=order_routers,
            palette=pal,
            errorbar=("ci", 95),
            capsize=0.08,
            ax=ax,
        )
        ax.set_title(ylabel)
        ax.set_xlabel("Сценарій")
        ax.set_ylabel(ylabel)
        ax.legend(title="Алгоритм", fontsize=9)

    fig.suptitle("Порівняння алгоритмів маршрутизації за сценаріями S1–S5 (95% CI)", fontsize=14, y=1.01)
    fig.tight_layout()
    _save_fig(fig, out_dir, "fig_scenarios_comparison")


def plot_time_series_panel(
    results_by_router: Dict[str, SimulationResult],
    scenario: str,
    out_dir: Path,
) -> None:
    """Синхронізована часова панель еволюції D_p95, PLR, MLU та Churn із маркерами подій."""
    fig, axes = plt.subplots(4, 1, figsize=(12.0, 10.5), sharex=True)
    panels = [
        ("delay_p95_ms", "Затримка p95 (мс)"),
        ("plr", "Частка втрат (PLR)"),
        ("mlu", "Макс. завантаження (MLU)"),
        ("churn_flow", "Перемаршрутизація (Churn)"),
    ]

    # Знаходимо епохи відмов/відновлень із першого результату
    first_res = next(iter(results_by_router.values()))
    fail_epochs = [ev["epoch"] for ev in first_res.events_log if ev.get("event") == "link_failure"]
    rec_epochs = [ev["epoch"] for ev in first_res.events_log if ev.get("event") == "link_recovery"]

    for ax, (col, ylabel) in zip(axes, panels):
        for r_name, sim_res in results_by_router.items():
            df = sim_res.epoch_metrics
            eval_df = df[~df["is_warmup"]]
            ax.plot(
                eval_df["epoch"],
                eval_df[col],
                label=r_name,
                color=PALETTE.get(r_name, None),
                linewidth=2.0 if "P-MOACO" in r_name else 1.4,
                alpha=0.95 if "P-MOACO" in r_name else 0.78,
            )
        for fe in fail_epochs:
            ax.axvline(fe, color="#C0392B", linestyle="--", alpha=0.55, linewidth=1.2)
        for re in rec_epochs:
            ax.axvline(re, color="#27AE60", linestyle=":", alpha=0.55, linewidth=1.2)
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.35)

    axes[0].legend(loc="upper right", ncol=len(results_by_router))
    axes[-1].set_xlabel("Епоха симуляції t")
    fig.suptitle(f"Динаміка критеріїв оптимізації в часі (Сценарій {scenario})", fontsize=13.5, y=0.995)
    fig.tight_layout()
    _save_fig(fig, out_dir, f"fig_timeseries_{scenario}")


def plot_ablation_study(ablation_df: pd.DataFrame, out_dir: Path) -> None:
    """Box/strip-діаграма абляційного дослідження внеску кожного механізму P-MOACO."""
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.8))
    metrics = [
        ("delay_p95_ms", "Затримка p95 (мс)"),
        ("plr", "Частка втрат (PLR)"),
        ("mlu_mean", "Середній MLU"),
    ]
    order = [m for m in ["P-MOACO_Full", "NoPred", "NoAdaptEvap", "NoReliability", "NoHysteresis"] if m in ablation_df["router"].unique()]
    pal = {m: PALETTE.get(m, "#5D6D7E") for m in order}

    for ax, (col, title) in zip(axes, metrics):
        sns.boxplot(
            data=ablation_df,
            x="scenario",
            y=col,
            hue="router",
            hue_order=order,
            palette=pal,
            ax=ax,
        )
        ax.set_title(title)
        ax.set_xlabel("Сценарій")
        ax.set_ylabel(title)
        ax.legend(title="Варіант", fontsize=8)

    fig.suptitle("Абляційне дослідження: внесок прогнозування, адаптивного випаровування та надійності", fontsize=13, y=1.02)
    fig.tight_layout()
    _save_fig(fig, out_dir, "fig_ablation_study")


def plot_scalability(scale_df: pd.DataFrame, out_dir: Path) -> None:
    """Log-log графіки масштабованості часу обчислення та пам'яті для 20, 50, 100, 200 вузлів."""
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8))

    for ratio, grp in scale_df.groupby("flow_ratio_label"):
        axes[0].plot(grp["n_nodes"], grp["comp_time_ms"], marker="o", linewidth=2.0, label=f"Потоки: {ratio}")
        axes[1].plot(grp["n_nodes"], grp["peak_ram_mb"], marker="s", linewidth=2.0, label=f"Потоки: {ratio}")

    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xticks([20, 50, 100, 200])
    axes[0].get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    axes[0].set_title("Час обчислення однієї епохи P-MOACO (log-log)")
    axes[0].set_xlabel("Кількість вузлів |V|")
    axes[0].set_ylabel("Середній час епохи (мс)")
    axes[0].legend()

    axes[1].set_xscale("log")
    axes[1].set_xticks([20, 50, 100, 200])
    axes[1].get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    axes[1].set_title("Пікове споживання оперативної пам'яті")
    axes[1].set_xlabel("Кількість вузлів |V|")
    axes[1].set_ylabel("Пікова пам'ять RAM (МБ)")
    axes[1].legend()

    fig.tight_layout()
    _save_fig(fig, out_dir, "fig_scalability")


def plot_pareto_front_3d(
    pareto_pts: np.ndarray,
    selected_pt: Optional[np.ndarray],
    out_dir: Path,
    scenario: str = "S3",
) -> None:
    """Тривимірна візуалізація архіву недомінованих розв'язків Парето та робочої точки ОПР."""
    if pareto_pts is None or len(pareto_pts) == 0:
        return

    fig = plt.figure(figsize=(8.5, 6.5))
    ax = fig.add_subplot(111, projection="3d")
    sc = ax.scatter(
        pareto_pts[:, 0],
        pareto_pts[:, 1] * 100.0,
        pareto_pts[:, 2],
        c=pareto_pts[:, 2],
        cmap="viridis",
        s=55,
        alpha=0.85,
        label="Архів Парето A(t)",
    )
    if selected_pt is not None:
        ax.scatter(
            [selected_pt[0]],
            [selected_pt[1] * 100.0],
            [selected_pt[2]],
            color="#E74C3C",
            marker="*",
            s=220,
            edgecolor="black",
            linewidth=0.8,
            label="Вибраний розв'язок X*(t) (Чебишов)",
        )

    ax.set_xlabel("F1: Затримка (мс)", labelpad=8)
    ax.set_ylabel("F2: Втрати (%)", labelpad=8)
    ax.set_zlabel("F3: MLU", labelpad=8)
    ax.set_title(f"Апроксимація 3D-фронту Парето та робоча точка (Сценарій {scenario})")
    fig.colorbar(sc, ax=ax, shrink=0.65, pad=0.1, label="MLU")
    ax.legend(loc="upper left")
    _save_fig(fig, out_dir, f"fig_pareto_front_{scenario}")


def plot_topology_heatmap_and_gif(
    topology: NetworkTopology,
    sim_res: SimulationResult,
    out_dir: Path,
    make_gif: bool = True,
) -> None:
    """
    Створює статичний знімок теплової карти завантаження з'єднань (PNG/SVG)
    з виділенням обраних маршрутів та анімований GIF еволюції завантаження графа.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    pos = topology.positions
    util_hist = sim_res.link_util_history
    avail_hist = sim_res.avail_history
    if util_hist.size == 0:
        return

    # Групуємо пари орієнтованих дуг (u, v) і (v, u) для візуально чистого графа
    undir_pairs = []
    seen = set()
    for eid, (u, v) in enumerate(topology.edges):
        key = (min(u, v), max(u, v))
        if key in seen:
            continue
        seen.add(key)
        rev = topology.edge_to_id.get((v, u), eid)
        undir_pairs.append((u, v, eid, rev))

    cmap = mcolors.LinearSegmentedColormap.from_list("net_load", ["#2ECC71", "#F1C40F", "#E67E22", "#E74C3C"])

    def _draw_frame(ax: plt.Axes, t: int) -> None:
        ax.clear()
        segs, colors, widths = [], [], []
        failed_segs = []

        for u, v, e1, e2 in undir_pairs:
            p1, p2 = pos[u], pos[v]
            is_up = (avail_hist[t, e1] > 0.5) and (avail_hist[t, e2] > 0.5)
            if not is_up:
                failed_segs.append([p1, p2])
                continue
            u_val = max(util_hist[t, e1], util_hist[t, e2])
            segs.append([p1, p2])
            colors.append(cmap(min(u_val / 1.05, 1.0)))
            c_norm = 0.5 * (topology.nominal_capacity[e1] + topology.nominal_capacity[e2]) / 100.0
            widths.append(1.2 + 2.0 * c_norm)

        if segs:
            lc = LineCollection(segs, colors=colors, linewidths=widths, alpha=0.88, zorder=1)
            ax.add_collection(lc)
        if failed_segs:
            lc_f = LineCollection(failed_segs, colors="#C0392B", linewidths=2.2, linestyles="dashed", zorder=2)
            ax.add_collection(lc_f)

        # Накладання 2 прикладів маршрутів (якщо є збережений розподіл на епосі)
        if t in sim_res.allocations_sample:
            sample_alloc = sim_res.allocations_sample[t]
            for fid_show, col_r in [(0, "#1B4F72"), (1, "#6C3483")]:
                for path, frac in sample_alloc.get(fid_show, []):
                    xs = [pos[node, 0] for node in path]
                    ys = [pos[node, 1] for node in path]
                    ax.plot(xs, ys, color=col_r, linewidth=2.6 * frac + 1.0, alpha=0.75, zorder=3)

        ax.scatter(pos[:, 0], pos[:, 1], s=75, color="#2C3E50", edgecolor="white", linewidth=0.9, zorder=4)
        for node in range(topology.n_nodes):
            ax.text(pos[node, 0], pos[node, 1], str(node), color="white", fontsize=6.5, ha="center", va="center", zorder=5)

        row = sim_res.epoch_metrics.iloc[t]
        ax.set_title(
            f"{sim_res.router_name} | Сценарій {sim_res.scenario} | Епоха t={t} | "
            f"MLU={row['mlu']:.2f}, D_p95={row['delay_p95_ms']:.1f} мс, PLR={row['plr']*100:.2f}%",
            fontsize=10.5,
        )
        ax.set_xlim(-5, 105)
        ax.set_ylim(-5, 105)
        ax.set_xticks([])
        ax.set_yticks([])

    # 1. Статичний знімок у середині експерименту (після warmup)
    mid_t = len(sim_res.epoch_metrics) // 2
    fig, ax = plt.subplots(figsize=(8.8, 7.0))
    _draw_frame(ax, mid_t)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=mcolors.Normalize(vmin=0.0, vmax=1.05))
    sm.set_array([])
    fig.colorbar(sm, ax=ax, fraction=0.04, pad=0.02, label="Завантаження каналу u_e(t)")
    _save_fig(fig, out_dir, f"fig_topology_heatmap_{sim_res.scenario}")

    # 2. Анімований GIF еволюції стану мережі
    if make_gif:
        start_t = int(sim_res.epoch_metrics[~sim_res.epoch_metrics["is_warmup"]]["epoch"].min())
        end_t = int(sim_res.epoch_metrics["epoch"].max())
        frames = list(range(start_t, end_t + 1, max(1, (end_t - start_t) // 35)))

        fig_a, ax_a = plt.subplots(figsize=(8.2, 6.6))
        sm_a = plt.cm.ScalarMappable(cmap=cmap, norm=mcolors.Normalize(vmin=0.0, vmax=1.05))
        sm_a.set_array([])
        fig_a.colorbar(sm_a, ax=ax_a, fraction=0.04, pad=0.02, label="Завантаження u_e(t)")

        anim = FuncAnimation(fig_a, lambda idx: _draw_frame(ax_a, frames[idx]), frames=len(frames), interval=240)
        gif_path = out_dir / f"anim_network_{sim_res.scenario}_{sim_res.router_name}.gif"
        anim.save(gif_path, writer=PillowWriter(fps=4))
        plt.close(fig_a)
