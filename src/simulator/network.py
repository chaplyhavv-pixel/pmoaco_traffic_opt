"""Двошкальний симулятор динамічної SDN-мережі з ізоляцією CRN, FIFO-чергами та сценаріями S1–S5."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple, Union
import networkx as nx
import numpy as np
import pandas as pd

from src.config import ExperimentConfig, MCDMConfig, SimulationConfig
from src.simulator.topology import NetworkTopology, generate_topology
from src.routers.base import (
    BaseRouter,
    FlowAllocation,
    FlowSpec,
    NetworkSnapshot,
    compute_hypervolume_3d,
    compute_route_churn,
    evaluate_objectives,
    path_to_edge_ids,
)


@dataclass
class SimulationResult:
    """Повний результат одного прогону симулятора для заданих сценарію, seed і маршрутизатора."""

    scenario: str
    seed: int
    router_name: str
    epoch_metrics: pd.DataFrame
    summary: Dict[str, float]
    events_log: List[Dict[str, Any]] = field(default_factory=list)
    link_util_history: np.ndarray = field(default_factory=lambda: np.empty((0, 0), dtype=np.float64))
    avail_history: np.ndarray = field(default_factory=lambda: np.empty((0, 0), dtype=np.float64))
    allocations_sample: Dict[int, FlowAllocation] = field(default_factory=dict)
    pareto_snapshot: Optional[np.ndarray] = None
    selected_snapshot: Optional[np.ndarray] = None

    @property
    def method(self) -> str:
        return self.router_name


class DynamicNetworkSimulator:
    """
    Двошкальний дискретно-потоковий симулятор динамічної магістральної мережі:
      - Макрокрок Δt (epoch_sec): збір телеметрії, прогнозування, оптимізація маршрутів;
      - Мікрокрок δt = Δt / micro_ticks_per_epoch: оновлення FIFO-буферів (tail-drop) для
        фізично достовірного оцінювання втрат (PLR) та 95-го перцентиля затримки (D_p95).

    Використовує Common Random Numbers (CRN) через numpy.random.SeedSequence для повної
    ізоляції топології, трафіку, дискретних подій і стохастики алгоритму маршрутизації.
    """

    def __init__(
        self,
        cfg: Union[SimulationConfig, ExperimentConfig],
        scenario: str = "S1",
        seed: Optional[int] = None,
    ) -> None:
        if isinstance(cfg, ExperimentConfig):
            self.sim_cfg = cfg.simulation
            self.mcdm_cfg = cfg.mcdm
            self.window_size = cfg.prediction.window_size
        else:
            self.sim_cfg = cfg
            self.mcdm_cfg = MCDMConfig()
            self.window_size = max(25, cfg.warmup_epochs)

        self.scenario = scenario.upper()
        if self.scenario not in ("S1", "S2", "S3", "S4", "S5"):
            raise ValueError(f"Невідомий сценарій симуляції: {scenario}")

        self.seed = self.sim_cfg.base_seed if seed is None else int(seed)

        # Ізольовані потоки генераторів випадкових чисел (CRN)
        root_ss = np.random.SeedSequence(self.seed)
        ss_topo, ss_traffic, ss_events, ss_algo = root_ss.spawn(4)
        self._rng_topo = np.random.default_rng(ss_topo)
        self._rng_traffic = np.random.default_rng(ss_traffic)
        self._rng_events = np.random.default_rng(ss_events)
        self._ss_algo = ss_algo

        # 1. Побудова двозв'язної топології
        self.topology: NetworkTopology = generate_topology(
            n_nodes=self.sim_cfg.n_nodes,
            topology_type=self.sim_cfg.topology_type,
            rng=self._rng_topo,
        )

        # 2. Генерація керованих потоків K(t)
        self.base_flows: List[FlowSpec] = self._generate_flows()

        # 3. Попередня генерація строго екзогенних часових рядів (T, m, 5), профілів потоків і подій
        self._events_schedule: List[Dict[str, Any]] = []
        self._exo_true: np.ndarray = np.empty(0)
        self._exo_observed_history: np.ndarray = np.empty(0)
        self._flow_rates: np.ndarray = np.empty(0)
        self._micro_jitter: np.ndarray = np.empty(0)
        self._precompute_scenario_traces()

        # Публічні зрізи екзогенних трас для бенчмарку прогнозування (П3) та тестів
        self.cap_trace: np.ndarray = self._exo_true[:, :, 0]
        self.bg_trace: np.ndarray = self._exo_true[:, :, 1]
        self.delay_trace: np.ndarray = self._exo_true[:, :, 2]
        self.loss_trace: np.ndarray = self._exo_true[:, :, 3]
        self.avail_trace: np.ndarray = self._exo_true[:, :, 4]

    def _generate_flows(self) -> List[FlowSpec]:
        """Формує набір керованих потоків (real-time з S_k=1 та bulk з S_k∈{2,3})."""
        n = self.topology.n_nodes
        k_flows = self.sim_cfg.n_flows
        flows: List[FlowSpec] = []

        mean_cap = float(np.mean(self.topology.nominal_capacity))
        avg_hops = max(2.0, float(np.log2(max(n, 4))))
        total_budget = 0.28 * float(np.sum(self.topology.nominal_capacity)) / avg_hops
        mean_flow_rate = float(np.clip(total_budget / max(k_flows, 1), 4.0, 0.25 * mean_cap))

        used_pairs = set()
        for fid in range(k_flows):
            src, dst = 0, min(1, n - 1)
            for _ in range(50):
                src = int(self._rng_traffic.integers(0, n))
                dst = int(self._rng_traffic.integers(0, n))
                if src != dst and ((src, dst) not in used_pairs or len(used_pairs) >= n * (n - 1) // 2):
                    used_pairs.add((src, dst))
                    break

            is_rt = bool(self._rng_traffic.random() < 0.45)
            base_rate = float(
                np.clip(
                    mean_flow_rate * self._rng_traffic.uniform(0.55, 1.55),
                    2.0,
                    0.35 * mean_cap,
                )
            )
            if is_rt:
                flows.append(
                    FlowSpec(
                        flow_id=fid,
                        src=src,
                        dst=dst,
                        base_rate=base_rate,
                        current_rate=base_rate,
                        max_splits=1,
                        qos_class="realtime",
                        max_delay_ms=self.mcdm_cfg.sla_delay_ms * 0.85,
                        max_loss=self.mcdm_cfg.sla_loss * 0.5,
                    )
                )
            else:
                flows.append(
                    FlowSpec(
                        flow_id=fid,
                        src=src,
                        dst=dst,
                        base_rate=base_rate,
                        current_rate=base_rate,
                        max_splits=int(self._rng_traffic.choice([2, 3])),
                        qos_class="bulk",
                        max_delay_ms=self.mcdm_cfg.sla_delay_ms * 1.25,
                        max_loss=self.mcdm_cfg.sla_loss,
                    )
                )
        return flows

    def _build_flows_at_epoch(self, t: int) -> List[FlowSpec]:
        """Повертає список специфікацій потоків з актуальними інтенсивностями на епосі t."""
        flows_t: List[FlowSpec] = []
        for idx, bf in enumerate(self.base_flows):
            flows_t.append(
                FlowSpec(
                    flow_id=bf.flow_id,
                    src=bf.src,
                    dst=bf.dst,
                    base_rate=bf.base_rate,
                    current_rate=float(self._flow_rates[t, idx]),
                    max_splits=bf.max_splits,
                    qos_class=bf.qos_class,
                    max_delay_ms=bf.max_delay_ms,
                    max_loss=bf.max_loss,
                )
            )
        return flows_t

    def _select_critical_undirected_links(self, count: int = 2) -> List[Tuple[int, int]]:
        """Обирає транзитні неорієнтовані лінки з високою міжвузловою центральністю."""
        g_undir = self.topology.nx_graph.to_undirected()
        eb = nx.edge_betweenness_centrality(g_undir)
        ranked = sorted(eb.items(), key=lambda kv: kv[1], reverse=True)
        chosen: List[Tuple[int, int]] = []
        g_check = g_undir.copy()
        for (u, v), _ in ranked:
            g_tmp = g_check.copy()
            if g_tmp.has_edge(u, v):
                g_tmp.remove_edge(u, v)
                if nx.is_connected(g_tmp):
                    chosen.append((u, v))
                    if len(chosen) >= count:
                        break
        if not chosen:
            u, v = self.topology.edges[0]
            chosen.append((u, v))
        return chosen

    def _precompute_scenario_traces(self) -> None:
        """
        Детерміновано формує всі екзогенні траси на T епох:
          канали (T, m, 5): [capacity, background_traffic, base_delay_ms, phys_loss, available].
        """
        T = self.sim_cfg.n_epochs
        W_warm = min(self.sim_cfg.warmup_epochs, max(1, T // 3))
        m = self.topology.n_edges
        k_flows = len(self.base_flows)
        n_micro = self.sim_cfg.micro_ticks_per_epoch

        t_grid = np.arange(T, dtype=np.float64)
        c0 = self.topology.nominal_capacity
        d0 = self.topology.base_delay_ms
        p0 = self.topology.base_phys_loss

        phase_bg = self._rng_traffic.uniform(0.0, 2.0 * np.pi, size=m)
        period_bg = self._rng_traffic.uniform(18.0, 26.0, size=m)
        bg_base_ratio = self._rng_traffic.uniform(0.14, 0.28, size=m)

        cap = np.repeat(c0[None, :], T, axis=0)
        bg = np.zeros((T, m), dtype=np.float64)
        delay = np.repeat(d0[None, :], T, axis=0)
        ploss = np.repeat(p0[None, :], T, axis=0)
        avail = np.ones((T, m), dtype=np.float64)

        ar_state = np.zeros(m, dtype=np.float64)
        for t in range(T):
            eps = self._rng_traffic.normal(0.0, 0.018, size=m)
            ar_state = 0.78 * ar_state + eps
            seasonal = 0.06 * np.sin(2.0 * np.pi * t / period_bg + phase_bg)
            ratio = np.clip(bg_base_ratio + seasonal + ar_state, 0.05, 0.55)
            bg[t] = ratio * c0

        base_rates = np.array([f.base_rate for f in self.base_flows], dtype=np.float64)
        flow_rates = np.repeat(base_rates[None, :], T, axis=0)
        flow_phase = self._rng_traffic.uniform(0.0, 2.0 * np.pi, size=k_flows)
        for t in range(T):
            fluct = 1.0 + 0.08 * np.sin(2.0 * np.pi * t / 20.0 + flow_phase) + self._rng_traffic.normal(0.0, 0.03, size=k_flows)
            flow_rates[t] = np.maximum(1.0, base_rates * fluct)

        delay = np.maximum(0.5, delay * (1.0 + self._rng_traffic.normal(0.0, 0.015, size=(T, m))))
        ploss = np.clip(ploss * (1.0 + self._rng_traffic.normal(0.0, 0.05, size=(T, m))), 1e-5, 0.05)

        events: List[Dict[str, Any]] = []

        if self.scenario == "S1":
            center = W_warm + 0.55 * max(T - W_warm, 10)
            width = max((T - W_warm) / 6.0, 6.0)
            ramp = 0.65 + 1.05 / (1.0 + np.exp(-(t_grid - center) / width))
            flow_rates *= ramp[:, None]
            bg *= (0.85 + 0.55 * (ramp - 0.65) / 1.05)[:, None]
            events.append({"epoch": int(center), "event": "load_ramp_mid", "type": "load_ramp_mid", "details": "Логістичне зростання трафіку"})

        elif self.scenario == "S2":
            n_burst_flows = max(2, int(round(0.22 * k_flows)))
            span = max(T - W_warm - 12, 12)
            burst_starts = [
                min(T - 6, W_warm + int(0.18 * span)),
                min(T - 6, W_warm + int(0.50 * span)),
                min(T - 6, W_warm + int(0.78 * span)),
            ]
            for b_idx, t_start in enumerate(burst_starts):
                dur = int(self._rng_events.integers(5, 10))
                t_end = min(T, t_start + dur)
                mult = float(self._rng_events.uniform(2.5, 3.4))
                chosen_f = self._rng_events.choice(k_flows, size=min(n_burst_flows, k_flows), replace=False)
                flow_rates[t_start:t_end, chosen_f] *= mult
                hot_edges = self._rng_events.choice(m, size=max(2, m // 7), replace=False)
                bg[t_start:t_end, hot_edges] = np.minimum(
                    0.75 * c0[hot_edges],
                    bg[t_start:t_end, hot_edges] * 1.9,
                )
                events.append(
                    {
                        "epoch": int(t_start),
                        "event": f"flash_crowd_{b_idx + 1}",
                        "type": f"flash_crowd_{b_idx + 1}",
                        "duration": int(dur),
                        "multiplier": round(mult, 2),
                    }
                )

        elif self.scenario == "S3":
            mod_edges = self._rng_events.choice(m, size=max(4, int(0.45 * m)), replace=False)
            c_phase = self._rng_events.uniform(0.0, 2.0 * np.pi, size=len(mod_edges))
            c_period = self._rng_events.uniform(16.0, 24.0, size=len(mod_edges))
            for idx, eid in enumerate(mod_edges):
                wave = 1.0 - 0.30 * (0.5 + 0.5 * np.sin(2.0 * np.pi * t_grid / c_period[idx] + c_phase[idx]))
                cap[:, eid] = np.maximum(0.45 * c0[eid], c0[eid] * wave)
                delay[:, eid] = d0[eid] * (1.0 + 0.25 * (1.0 - wave))
            flow_rates *= 1.18
            events.append({"epoch": int(W_warm), "event": "periodic_sla_start", "type": "periodic_sla_start", "affected_edges": int(len(mod_edges))})

        elif self.scenario == "S4":
            crit_links = self._select_critical_undirected_links(count=2)
            span = max(T - W_warm - 6, 10)
            t_fail1 = min(T - 6, W_warm + int(0.25 * span))
            t_rec1 = min(T - 2, t_fail1 + max(5, int(0.22 * span)))

            u1, v1 = crit_links[0]
            e1a = self.topology.edge_to_id[(u1, v1)]
            e1b = self.topology.edge_to_id[(v1, u1)]
            avail[t_fail1:t_rec1, [e1a, e1b]] = 0.0
            events.append({"epoch": int(t_fail1), "event": "link_failure", "type": "link_failure", "link": [int(u1), int(v1)]})
            events.append({"epoch": int(t_rec1), "event": "link_recovery", "type": "link_recovery", "link": [int(u1), int(v1)]})

            if len(crit_links) >= 2 and T - W_warm >= 16:
                u2, v2 = crit_links[1]
                e2a = self.topology.edge_to_id[(u2, v2)]
                e2b = self.topology.edge_to_id[(v2, u2)]
                t_flap = min(T - 4, W_warm + int(0.65 * span))
                avail[t_flap : min(T, t_flap + 3), [e2a, e2b]] = 0.0
                events.append({"epoch": int(t_flap), "event": "link_failure", "type": "link_flap_down", "link": [int(u2), int(v2)]})
                if t_flap + 3 < T:
                    events.append({"epoch": int(t_flap + 3), "event": "link_recovery", "type": "link_flap_up", "link": [int(u2), int(v2)]})
            flow_rates *= 1.15

        elif self.scenario == "S5":
            mod_edges = self._rng_events.choice(m, size=max(4, m // 3), replace=False)
            for eid in mod_edges:
                wave = 1.0 - 0.22 * (0.5 + 0.5 * np.sin(2.0 * np.pi * t_grid / 20.0))
                cap[:, eid] = c0[eid] * wave
            flow_rates *= 1.12
            events.append({"epoch": int(W_warm), "event": "forecast_corruption_active", "type": "forecast_corruption_active", "details": "Шум + bias + false alarms"})

        exo_true = np.stack([cap, bg, delay, ploss, avail], axis=-1)
        exo_obs = exo_true.copy()

        micro_jitter = np.clip(
            1.0 + self._rng_traffic.normal(0.0, 0.14, size=(T, n_micro, m)),
            0.55,
            1.65,
        )

        self._exo_true = exo_true
        self._exo_observed_history = exo_obs
        self._flow_rates = flow_rates
        self._micro_jitter = micro_jitter
        self._events_schedule = sorted(events, key=lambda e: int(e["epoch"]))

    def generate_exogenous_trace(self) -> np.ndarray:
        """Повертає копію екзогенного тензора форми (T, m, 5) для walk-forward верифікації (П3)."""
        return self._exo_true.copy()

    def _simulate_micro_ticks(
        self,
        epoch: int,
        allocation: FlowAllocation,
        flows: List[FlowSpec],
        cap: np.ndarray,
        bg: np.ndarray,
        base_delay: np.ndarray,
        phys_loss: np.ndarray,
        avail: np.ndarray,
        queue_mb: np.ndarray,
    ) -> Tuple[float, float, float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Виконує мікрокрокове моделювання FIFO-черг (tail-drop) протягом епохи Δt."""
        m = self.topology.n_edges
        n_micro = self.sim_cfg.micro_ticks_per_epoch
        dt = self.sim_cfg.epoch_sec / max(n_micro, 1)
        buffer_mb = self.sim_cfg.buffer_sec * self.topology.nominal_capacity
        edge_to_id = self.topology.edge_to_id

        managed_load = np.zeros(m, dtype=np.float64)
        parsed_flows: List[Tuple[float, List[Tuple[List[int], float]]]] = []

        for flow in flows:
            splits = allocation.get(flow.flow_id, [])
            p_list: List[Tuple[List[int], float]] = []
            for path, frac in splits:
                if frac <= 0.0:
                    continue
                eids = path_to_edge_ids(path, edge_to_id)
                p_list.append((eids, frac))
                vol = flow.current_rate * frac
                for eid in eids:
                    managed_load[eid] += vol
            parsed_flows.append((flow.current_rate, p_list))

        base_edge_load = bg + managed_load
        safe_cap = np.where(avail > 0.5, np.maximum(cap, 1e-6), 1e-6)

        q = np.where(avail > 0.5, queue_mb.copy(), 0.0)
        edge_delay_ticks = np.zeros((n_micro, m), dtype=np.float64)
        arrived_total = np.zeros(m, dtype=np.float64)
        dropped_total = np.zeros(m, dtype=np.float64)

        jitter_ep = self._micro_jitter[epoch]
        for tau in range(n_micro):
            inst_rate = base_edge_load * jitter_ep[tau]
            arrival = inst_rate * dt
            service = np.where(avail > 0.5, cap * dt, 0.0)

            arrived_total += arrival
            q_next = q + arrival - service
            overflow = np.maximum(0.0, q_next - buffer_mb)
            drop_tick = np.where(avail > 0.5, overflow, arrival)
            dropped_total += drop_tick
            q = np.where(avail > 0.5, np.clip(q_next, 0.0, buffer_mb), 0.0)

            q_delay_ms = np.where(avail > 0.5, (q / safe_cap) * 1000.0, 1e4)
            edge_delay_ticks[tau] = np.where(avail > 0.5, base_delay + q_delay_ms, 1e4)

        obs_delay_e = np.mean(edge_delay_ticks, axis=0)
        drop_prob_e = np.where(
            avail > 0.5,
            np.clip(dropped_total / np.maximum(arrived_total, 1e-9), 0.0, 1.0),
            1.0,
        )
        obs_loss_e = np.where(
            avail > 0.5,
            1.0 - (1.0 - phys_loss) * (1.0 - drop_prob_e),
            1.0,
        )
        obs_util_e = np.where(avail > 0.5, base_edge_load / safe_cap, 0.0)
        active_mask = avail > 0.5
        mlu = float(np.max(obs_util_e[active_mask])) if np.any(active_mask) else 2.0

        sample_delays: List[float] = []
        sample_weights: List[float] = []
        plr_num = 0.0
        total_rate = 0.0

        for rate, p_list in parsed_flows:
            total_rate += rate
            if not p_list:
                sample_delays.append(1e4)
                sample_weights.append(rate)
                plr_num += rate * 1.0
                continue

            for eids, frac in p_list:
                w = rate * frac
                path_tick_delays = np.sum(edge_delay_ticks[:, eids], axis=1)
                sample_delays.extend(path_tick_delays.tolist())
                sample_weights.extend([w / n_micro] * n_micro)

                if any(avail[eid] < 0.5 for eid in eids):
                    path_loss = 1.0
                else:
                    path_loss = 1.0 - float(np.prod(1.0 - obs_loss_e[eids]))
                plr_num += w * path_loss

        d_arr = np.asarray(sample_delays, dtype=np.float64)
        w_arr = np.asarray(sample_weights, dtype=np.float64)
        w_sum = float(np.sum(w_arr)) + 1e-12
        delay_mean_ms = float(np.sum(d_arr * w_arr) / w_sum)

        order = np.argsort(d_arr)
        d_sorted = d_arr[order]
        cdf = np.cumsum(w_arr[order]) / w_sum
        idx_95 = min(int(np.searchsorted(cdf, 0.95)), len(d_sorted) - 1)
        delay_p95_ms = float(d_sorted[idx_95])

        plr = float(plr_num / max(total_rate, 1e-9))
        return delay_mean_ms, delay_p95_ms, plr, mlu, obs_delay_e, obs_loss_e, obs_util_e, q

    def run(
        self,
        router: BaseRouter,
        save_logs: bool = False,
        log_subdir: Optional[str] = None,
    ) -> SimulationResult:
        """Запускає повний прогін симулятора на T епох для заданого маршрутизатора."""
        algo_rng = np.random.default_rng(self._ss_algo)
        router.reset(self.topology, algo_rng)

        T = self.sim_cfg.n_epochs
        warmup = min(self.sim_cfg.warmup_epochs, max(0, T - 1))
        m = self.topology.n_edges
        W = self.window_size
        mid_t = T // 2
        sample_step = max(1, T // 25)

        queue_mb = np.zeros(m, dtype=np.float64)
        obs_delay = self.topology.base_delay_ms.copy()
        obs_loss = self.topology.base_phys_loss.copy()
        obs_util = np.zeros(m, dtype=np.float64)

        prev_alloc: Optional[FlowAllocation] = None
        prev_avail = np.ones(m, dtype=np.float64)

        epoch_logs: List[Dict[str, Any]] = []
        link_util_hist = np.zeros((T, m), dtype=np.float64)
        avail_hist = np.zeros((T, m), dtype=np.float64)
        allocations_sample: Dict[int, FlowAllocation] = {}
        pareto_snapshot: Optional[np.ndarray] = None
        selected_snapshot: Optional[np.ndarray] = None

        for t in range(T):
            cap = self._exo_true[t, :, 0]
            bg = self._exo_true[t, :, 1]
            b_delay = self._exo_true[t, :, 2]
            p_loss = self._exo_true[t, :, 3]
            avail = self._exo_true[t, :, 4]
            flows_t = self._build_flows_at_epoch(t)

            hist_start = max(0, t - W + 1)
            exo_hist = self._exo_observed_history[hist_start : t + 1].copy()

            snapshot = NetworkSnapshot(
                epoch=t,
                topology=self.topology,
                flows=flows_t,
                available=avail.copy(),
                capacity=cap.copy(),
                background_traffic=bg.copy(),
                base_delay_ms=b_delay.copy(),
                phys_loss=p_loss.copy(),
                observed_delay_ms=obs_delay.copy(),
                observed_loss=obs_loss.copy(),
                observed_utilization=obs_util.copy(),
                exogenous_history=exo_hist,
                theta_max=self.sim_cfg.theta_max,
                buffer_sec=self.sim_cfg.buffer_sec,
            )

            newly_failed = [
                eid for eid in range(m) if (prev_avail[eid] > 0.5 and avail[eid] < 0.5)
            ]
            recovery_time_ms = 0.0
            if newly_failed and prev_alloc is not None:
                t_frr0 = time.perf_counter()
                prev_alloc = router.on_link_failure(newly_failed, snapshot, prev_alloc)
                recovery_time_ms = (time.perf_counter() - t_frr0) * 1000.0
                router.prev_allocation = prev_alloc

            t0 = time.perf_counter()
            allocation = router.compute_routes(snapshot)
            comp_time_ms = (time.perf_counter() - t0) * 1000.0

            ev = evaluate_objectives(
                allocation=allocation,
                flows=flows_t,
                topology=self.topology,
                capacity=cap,
                background_traffic=bg,
                base_delay_ms=b_delay,
                phys_loss=p_loss,
                available=avail,
                theta_max=self.sim_cfg.theta_max,
                buffer_sec=self.sim_cfg.buffer_sec,
            )

            d_mean, d_p95, plr, mlu, obs_delay, obs_loss, obs_util, queue_mb = self._simulate_micro_ticks(
                epoch=t,
                allocation=allocation,
                flows=flows_t,
                cap=cap,
                bg=bg,
                base_delay=b_delay,
                phys_loss=p_loss,
                avail=avail,
                queue_mb=queue_mb,
            )

            churn_flow, churn_vol = compute_route_churn(prev_alloc, allocation, flows_t)

            arch_objs = getattr(router, "last_archive_objectives", None)
            if arch_objs is not None and len(arch_objs) > 0:
                hv = float(getattr(router, "last_hypervolume", compute_hypervolume_3d(arch_objs)))
            else:
                hv = compute_hypervolume_3d(ev.vector.reshape(1, 3))

            link_util_hist[t] = obs_util
            avail_hist[t] = avail
            if t == mid_t or (t >= warmup and t % sample_step == 0):
                allocations_sample[t] = allocation

            if arch_objs is not None and len(arch_objs) > 0:
                if t == mid_t or pareto_snapshot is None:
                    pareto_snapshot = arch_objs.copy()
                    sel_obj = getattr(router, "last_selected_objective", None)
                    selected_snapshot = sel_obj.copy() if sel_obj is not None else ev.vector.copy()

            epoch_logs.append(
                {
                    "epoch": t,
                    "is_warmup": bool(t < warmup),
                    "f1_delay_ms": ev.f1_delay_ms,
                    "f2_loss": ev.f2_loss,
                    "f3_mlu": ev.f3_mlu,
                    "delay_mean_ms": d_mean,
                    "delay_p95_ms": d_p95,
                    "plr": plr,
                    "mlu": mlu,
                    "churn_flow": churn_flow,
                    "churn_vol": churn_vol,
                    "comp_time_ms": comp_time_ms,
                    "recovery_time_ms": recovery_time_ms,
                    "hypervolume": hv,
                    "feasible": 1.0 if ev.feasible else 0.0,
                    "overload_penalty": ev.overload_penalty,
                    "n_failed_edges": int(np.sum(avail < 0.5)),
                }
            )

            prev_alloc = allocation
            prev_avail = avail.copy()

        df = pd.DataFrame(epoch_logs)
        eval_df = df[~df["is_warmup"]] if (~df["is_warmup"]).any() else df

        rec_vals = eval_df.loc[eval_df["recovery_time_ms"] > 0.0, "recovery_time_ms"]
        rec_time_sec = float(rec_vals.mean() / 1000.0) if len(rec_vals) > 0 else 0.0

        summary = {
            "delay_mean_ms": float(eval_df["delay_mean_ms"].mean()),
            "delay_p95_ms": float(eval_df["delay_p95_ms"].mean()),
            "plr": float(eval_df["plr"].mean()),
            "mlu_mean": float(eval_df["mlu"].mean()),
            "mlu_max": float(eval_df["mlu"].max()),
            "churn_flow": float(eval_df["churn_flow"].mean()),
            "churn_vol": float(eval_df["churn_vol"].mean()),
            "hypervolume": float(eval_df["hypervolume"].mean()),
            "recovery_time_sec": rec_time_sec,
            "comp_time_ms": float(eval_df["comp_time_ms"].mean()),
            "comp_time_p99_ms": float(np.percentile(eval_df["comp_time_ms"], 99)),
            "feasible_rate": float(eval_df["feasible"].mean()),
        }

        if save_logs:
            log_dir = Path(self.sim_cfg.output_dir) / (log_subdir or "logs")
            log_dir.mkdir(parents=True, exist_ok=True)
            safe_name = router.name.replace(" ", "_").replace("/", "_")
            try:
                df.to_parquet(log_dir / f"{safe_name}_seed{self.seed}.parquet", index=False)
            except Exception:
                df.to_csv(log_dir / f"{safe_name}_seed{self.seed}.csv", index=False)
            with open(log_dir / f"{safe_name}_seed{self.seed}_events.jsonl", "w", encoding="utf-8") as ef:
                for ev_rec in self._events_schedule:
                    ef.write(json.dumps(ev_rec, ensure_ascii=False) + "\n")

        return SimulationResult(
            scenario=self.scenario,
            seed=self.seed,
            router_name=router.name,
            epoch_metrics=df,
            summary=summary,
            events_log=list(self._events_schedule),
            link_util_history=link_util_hist,
            avail_history=avail_hist,
            allocations_sample=allocations_sample,
            pareto_snapshot=pareto_snapshot,
            selected_snapshot=selected_snapshot,
        )
