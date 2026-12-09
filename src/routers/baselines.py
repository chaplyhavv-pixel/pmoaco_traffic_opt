"""
Базові алгоритми маршрутизації для порівняння (Практичне завдання 2):
  1. ShortestPathRouter (SP / OSPF-like) — статичний найкоротший шлях;
  2. DynamicWeightedRouter (DWR) — реактивне періодичне оновлення ваг графа;
  3. StandardMOACO (MO-ACO) — стандартний багатокритеріальний ACO без прогнозування.
"""

from __future__ import annotations

from typing import List, Optional, Tuple
import numpy as np

from src.config import ACOConfig, MCDMConfig, PredictionConfig
from src.routers.base import (
    BaseRouter,
    FlowAllocation,
    NetworkSnapshot,
    fast_dijkstra,
    path_to_edge_ids,
)
from src.routers.pmoaco import PredictiveMOACO
from src.simulator.topology import NetworkTopology


class ShortestPathRouter(BaseRouter):
    """
    Маршрутизація за статичним найкоротшим шляхом (аналог OSPF).
    Перераховує шляхи лише при ініціалізації або зміні доступності ребер.
    """

    name = "SP_OSPF"

    def reset(self, topology: NetworkTopology, rng: np.random.Generator) -> None:
        super().reset(topology, rng)
        self._last_avail_key: Optional[bytes] = None

    def compute_routes(self, snapshot: NetworkSnapshot) -> FlowAllocation:
        avail_key = (snapshot.available > 0.5).tobytes()
        if self.prev_allocation is not None and self._last_avail_key == avail_key:
            return self.prev_allocation

        self._last_avail_key = avail_key
        # Класична OSPF-метрика: комбінація базової затримки та інверсії номінальної ємності
        static_weights = snapshot.topology.base_delay_ms + 100.0 / np.maximum(
            snapshot.topology.nominal_capacity, 1.0
        )
        alloc: FlowAllocation = {}
        for flow in snapshot.flows:
            p = fast_dijkstra(snapshot.topology, flow.src, flow.dst, snapshot.available, static_weights)
            alloc[flow.flow_id] = [(p, 1.0)] if p is not None else []

        self.prev_allocation = alloc
        return alloc


class DynamicWeightedRouter(BaseRouter):
    """
    Реактивна маршрутизація з періодичним оновленням ваг графа (DWR).
    На кожній епосі оновлює ваги ребер за поточними виміряними затримкою, втратами
    та опуклою штрафною функцією Fortz–Thorup від поточного завантаження u_e(t).
    """

    name = "DWR_Reactive"

    def __init__(self, weights: Tuple[float, float, float] = (0.40, 0.35, 0.25)):
        self.w = weights

    @staticmethod
    def _fortz_thorup_penalty(util: np.ndarray) -> np.ndarray:
        """Кусково-лінійна опукла функція штрафу за перевантаження ребра."""
        return np.where(
            util < 0.5,
            1.0 + util,
            np.where(
                util < 0.75,
                1.5 + 4.0 * (util - 0.5),
                np.where(
                    util < 0.90,
                    2.5 + 12.0 * (util - 0.75),
                    4.3 + 45.0 * (util - 0.90),
                ),
            ),
        )

    def compute_routes(self, snapshot: NetworkSnapshot) -> FlowAllocation:
        d_norm = snapshot.observed_delay_ms / (np.median(snapshot.topology.base_delay_ms) + 1.0)
        l_norm = snapshot.observed_loss / 0.02
        u_pen = self._fortz_thorup_penalty(snapshot.observed_utilization)

        dyn_weights = self.w[0] * d_norm + self.w[1] * l_norm + self.w[2] * u_pen
        dyn_weights = np.maximum(dyn_weights, 1e-4)

        alloc: FlowAllocation = {}
        edge_to_id = snapshot.topology.edge_to_id
        # Послідовне прокладання з інкрементальним урахуванням навантаження (та підтримкою розщеплення)
        working_weights = dyn_weights.copy()
        for flow in snapshot.flows:
            p1 = fast_dijkstra(snapshot.topology, flow.src, flow.dst, snapshot.available, working_weights)
            if p1 is None:
                alloc[flow.flow_id] = []
                continue

            if flow.max_splits >= 2 and flow.current_rate > 12.0:
                eids1 = path_to_edge_ids(p1, edge_to_id)
                temp_w = working_weights.copy()
                temp_w[eids1] *= 2.2
                p2 = fast_dijkstra(snapshot.topology, flow.src, flow.dst, snapshot.available, temp_w)
                if p2 is not None and p2 != p1:
                    alloc[flow.flow_id] = [(p1, 0.6), (p2, 0.4)]
                    working_weights[eids1] += 0.25
                    working_weights[path_to_edge_ids(p2, edge_to_id)] += 0.15
                else:
                    alloc[flow.flow_id] = [(p1, 1.0)]
                    working_weights[eids1] += 0.35
            else:
                alloc[flow.flow_id] = [(p1, 1.0)]
                working_weights[path_to_edge_ids(p1, edge_to_id)] += 0.35

        self.prev_allocation = alloc
        return alloc


def create_standard_moaco(
    aco_cfg: ACOConfig,
    pred_cfg: PredictionConfig,
    mcdm_cfg: MCDMConfig,
) -> PredictiveMOACO:
    """
    Створює стандартний багатокритеріальний мурашиний алгоритм без прогнозування (MO-ACO)
    як точний архітектурний двійник P-MOACO для коректного порівняння.
    """
    return PredictiveMOACO(
        aco_cfg=aco_cfg,
        pred_cfg=pred_cfg,
        mcdm_cfg=mcdm_cfg,
        predictor=None,
        use_prediction=False,
        use_adaptive_evap=False,
        use_reliability=False,
        use_hysteresis=True,
        name="MO-ACO",
    )
