"""
Повна реалізація проактивного багатокритеріального мурашиного алгоритму
із прогнозуванням змін графа (P-MOACO).

Включає:
  - розподіл переваг колонії за методом Даса–Денніса;
  - побудову маршрутів із дискретно-обмеженим S_k-розщепленням і локальним випаровуванням;
  - оператор ремонту перевантажених ребер;
  - прогнозно-адаптивну феромонну пам'ять (MMAS + D_e^pred + γ_e + PTS антистагнація);
  - архів недомінованих розв'язків Парето (Crowding Distance + точний 3D Hypervolume);
  - MCDM-селектор (SLA + доповнена скаляризація Чебишова + гістерезис переконфігурації);
  - дворівневий контур аварійної перемаршрутизації (Fast Reroute + Warm-Start).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from src.config import ACOConfig, MCDMConfig, PredictionConfig
from src.predictors.models import BaseLinkPredictor, HoltWintersPredictor, LinkForecast
from src.routers.base import (
    BaseRouter,
    FlowAllocation,
    FlowSpec,
    NetworkSnapshot,
    ObjectiveEvaluation,
    PathTuple,
    compute_edge_analytics,
    compute_k_diverse_paths,
    compute_route_churn,
    evaluate_objectives,
    fast_dijkstra,
    path_to_edge_ids,
)
from src.simulator.topology import NetworkTopology


@dataclass
class ArchiveEntry:
    """Елемент архіву недомінованих розв'язків Парето A(t)."""

    allocation: FlowAllocation
    evaluation: ObjectiveEvaluation
    used_edges: np.ndarray  # Бінарний вектор (m,) використаних ребер


def generate_das_dennis_weights(n_ants: int) -> np.ndarray:
    """
    Генерує рівномірно розподілені вектори ваг w^(a) = (w1, w2, w3) на симплексі
    для рівномірного дослідження тривимірного фронту Парето.
    """
    # Знаходимо мінімальну кількість розбиттів p, щоб C(p+2, 2) >= n_ants
    p = 1
    while (p + 1) * (p + 2) // 2 < n_ants:
        p += 1

    grid = []
    for i in range(p + 1):
        for j in range(p + 1 - i):
            k = p - i - j
            grid.append([i / p, j / p, k / p])
    grid_arr = np.asarray(grid, dtype=np.float64)

    if len(grid_arr) == n_ants:
        return grid_arr
    # Рівномірна підвибірка зі збереженням крайніх вершин симплекса
    idx = np.linspace(0, len(grid_arr) - 1, n_ants, dtype=int)
    return grid_arr[idx]


def dominates(v_a: np.ndarray, v_b: np.ndarray) -> bool:
    """Перевірка домінування за Парето для задачі мінімізації: v_a ≺ v_b."""
    return bool(np.all(v_a <= v_b + 1e-12) and np.any(v_a < v_b - 1e-12))


def compute_hypervolume_3d(
    objectives: np.ndarray,
    ref_point: Tuple[float, float, float] = (200.0, 0.25, 1.50),
) -> float:
    """
    Обчислює точний нормований 3D гіпероб'єм (Hypervolume ∈ [0, 1]) множини недомінованих
    точок відносно фіксованої опорної точки ref_point методом зрізів уздовж 3-ї осі.
    """
    if objectives is None or len(objectives) == 0:
        return 0.0

    ref = np.asarray(ref_point, dtype=np.float64)
    # Нормалізація в куб [0, 1]^3 і фільтрація точок, що домінують опорну точку
    norm = objectives / np.maximum(ref, 1e-9)
    mask = np.all((norm >= 0.0) & (norm < 1.0), axis=1)
    pts = norm[mask]
    if len(pts) == 0:
        return 0.0

    # Сортування за зростанням 3-ї координати z
    order = np.argsort(pts[:, 2])
    pts = pts[order]

    hv = 0.0
    n = len(pts)
    for i in range(n):
        z_curr = pts[i, 2]
        z_next = pts[i + 1, 2] if i + 1 < n else 1.0
        dz = z_next - z_curr
        if dz <= 1e-12:
            continue

        # Обчислення 2D-площі домінування в проекції (x, y) для всіх точок 0..i
        xy = pts[: i + 1, :2]
        xy = xy[np.argsort(xy[:, 0])]
        area_2d = 0.0
        min_y = 1.0
        for x_val, y_val in xy:
            if y_val < min_y:
                area_2d += (1.0 - x_val) * (min_y - y_val)
                min_y = y_val
        hv += area_2d * dz

    return float(np.clip(hv, 0.0, 1.0))


class ParetoArchive:
    """Динамічний архів недомінованих розв'язків A(t) із обрізанням за Crowding Distance."""

    def __init__(self, max_size: int = 25):
        self.max_size = max_size
        self.entries: List[ArchiveEntry] = []

    def clear(self) -> None:
        self.entries = []

    def _effective_vector(self, entry: ArchiveEntry) -> np.ndarray:
        # Недопустимі розв'язки отримують штраф, щоб завжди поступатися допустимим
        if entry.evaluation.feasible:
            return entry.evaluation.vector
        pen = 1.0 + 10.0 * entry.evaluation.overload_penalty
        return entry.evaluation.vector + np.array([150.0 * pen, 0.5 * pen, 1.0 * pen])

    def update(self, candidate: ArchiveEntry) -> bool:
        """Додає кандидата в архів, якщо він недомінований, та видаляє доміновані ним."""
        v_new = self._effective_vector(candidate)
        to_keep: List[ArchiveEntry] = []

        for ex in self.entries:
            v_ex = self._effective_vector(ex)
            if dominates(v_ex, v_new) or np.allclose(v_ex, v_new, atol=1e-6):
                return False
            if not dominates(v_new, v_ex):
                to_keep.append(ex)

        to_keep.append(candidate)
        self.entries = to_keep

        if len(self.entries) > self.max_size:
            self._prune_crowding_distance()
        return True

    def _prune_crowding_distance(self) -> None:
        """Видаляє елементи з найменшою відстанню скупченості, зберігаючи крайні точки."""
        n = len(self.entries)
        vecs = np.array([self._effective_vector(e) for e in self.entries], dtype=np.float64)
        crowding = np.zeros(n, dtype=np.float64)

        for j in range(3):
            order = np.argsort(vecs[:, j])
            crowding[order[0]] = np.inf
            crowding[order[-1]] = np.inf
            span = vecs[order[-1], j] - vecs[order[0], j]
            if span < 1e-12:
                continue
            for idx in range(1, n - 1):
                crowding[order[idx]] += (vecs[order[idx + 1], j] - vecs[order[idx - 1], j]) / span

        keep_idx = np.argsort(crowding)[::-1][: self.max_size]
        self.entries = [self.entries[i] for i in keep_idx]

    def objective_matrix(self) -> np.ndarray:
        if not self.entries:
            return np.empty((0, 3), dtype=np.float64)
        return np.array([e.evaluation.vector for e in self.entries], dtype=np.float64)


class PredictiveMOACO(BaseRouter):
    """
    Мурашиний алгоритм із прогнозуванням змін графа для багатокритеріальної оптимізації
    мережевого трафіку (P-MOACO).

    Підтримує прапорці абляції для практичного завдання 7:
      - use_prediction: вмикає/вимикає проактивне прогнозування;
      - use_adaptive_evap: вмикає/вимикає прогнозно-адаптивне випаровування ρ_e^eff;
      - use_reliability: вмикає/вимикає масштабування довірою γ_e(t) і ризик-буфер;
      - use_hysteresis: вмикає/вимикає гістерезис переконфігурації в MCDM-селекторі.
    """

    def __init__(
        self,
        aco_cfg: ACOConfig,
        pred_cfg: PredictionConfig,
        mcdm_cfg: MCDMConfig,
        predictor: Optional[BaseLinkPredictor] = None,
        use_prediction: bool = True,
        use_adaptive_evap: bool = True,
        use_reliability: bool = True,
        use_hysteresis: bool = True,
        name: str = "P-MOACO",
    ):
        self.aco_cfg = aco_cfg
        self.pred_cfg = pred_cfg
        self.mcdm_cfg = mcdm_cfg
        self.predictor = predictor if predictor is not None else HoltWintersPredictor(pred_cfg)
        self.use_prediction = use_prediction
        self.use_adaptive_evap = use_adaptive_evap
        self.use_reliability = use_reliability
        self.use_hysteresis = use_hysteresis
        self.name = name

        self.ant_weights = generate_das_dennis_weights(aco_cfg.n_ants)
        self.archive = ParetoArchive(max_size=aco_cfg.archive_max_size)
        self.pheromones: np.ndarray = np.empty((3, 0), dtype=np.float64)
        self._cached_avail_key: Optional[bytes] = None
        self._candidate_paths: Dict[int, List[Tuple[PathTuple, List[int]]]] = {}

    def reset(self, topology: NetworkTopology, rng: np.random.Generator) -> None:
        super().reset(topology, rng)
        m = topology.n_edges
        # Ініціалізація багатокритеріальної феромонної пам'яті τ_e^(j)
        self.pheromones = np.full((3, m), 1.0, dtype=np.float64)
        self.archive.clear()
        self.predictor.reset(m)
        self._cached_avail_key = None
        self._candidate_paths = {}

    def _refresh_candidate_paths(self, snapshot: NetworkSnapshot) -> None:
        """Кешована генерація R реберно-різноманітних кандидатних шляхів на потік."""
        avail_key = (snapshot.available > 0.5).tobytes()
        if self._cached_avail_key == avail_key and len(self._candidate_paths) == len(snapshot.flows):
            return

        self._cached_avail_key = avail_key
        self._candidate_paths = {}
        edge_to_id = snapshot.topology.edge_to_id
        R = self.aco_cfg.candidate_k_paths

        for flow in snapshot.flows:
            paths = compute_k_diverse_paths(
                topology=snapshot.topology,
                src=flow.src,
                dst=flow.dst,
                available=snapshot.available,
                k=R,
                base_weights=snapshot.topology.base_delay_ms,
                penalty_factor=2.4,
            )
            self._candidate_paths[flow.flow_id] = [
                (p, path_to_edge_ids(p, edge_to_id)) for p in paths
            ]

    def _aggregate_forecast(
        self,
        snapshot: NetworkSnapshot,
        forecast: Optional[LinkForecast],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Агрегує багатокроковий прогноз на горизонт H із дисконтуванням ζ_h та ризик-буфером.
        Повертає: (eff_cap, eff_bg, eff_delay, eff_loss, eff_avail_prob, reliability).
        """
        m = snapshot.topology.n_edges
        if not self.use_prediction or forecast is None or snapshot.epoch < 3:
            return (
                snapshot.capacity.copy(),
                snapshot.background_traffic.copy(),
                snapshot.base_delay_ms.copy(),
                snapshot.phys_loss.copy(),
                snapshot.available.copy(),
                np.zeros(m, dtype=np.float64),
            )

        H = forecast.capacity.shape[0]
        zeta = self.pred_cfg.horizon_discount
        w_h = np.array([zeta ** h for h in range(H)], dtype=np.float64)
        w_h /= np.sum(w_h)

        # Дисконтований точковий прогноз на горизонт H
        pred_cap = np.tensordot(w_h, forecast.capacity, axes=([0], [0]))
        pred_bg = np.tensordot(w_h, forecast.background_traffic, axes=([0], [0]))
        pred_delay = np.tensordot(w_h, forecast.base_delay_ms, axes=([0], [0]))
        pred_loss = np.tensordot(w_h, forecast.phys_loss, axes=([0], [0]))
        pred_avail = np.min(forecast.avail_prob, axis=0)

        rel = forecast.reliability.copy() if self.use_reliability else np.ones(m, dtype=np.float64)

        # Плавне змішування поточного стану й прогнозу пропорційно надійності γ_e(t)
        mix = rel
        blended_cap = (1.0 - mix) * snapshot.capacity + mix * pred_cap
        blended_bg = (1.0 - mix) * snapshot.background_traffic + mix * pred_bg
        blended_delay = (1.0 - mix) * snapshot.base_delay_ms + mix * pred_delay
        blended_loss = (1.0 - mix) * snapshot.phys_loss + mix * pred_loss

        # Ризик-скориговані (песимістичні) оцінки з урахуванням σ̂_e при use_reliability=True
        if self.use_reliability:
            beta_r = 0.5 * (self.pred_cfg.risk_beta_realtime + self.pred_cfg.risk_beta_bulk)
            # Захисний буфер пропорційний оціненій невизначеності σ̂_e, але обмежений
            eff_cap = np.maximum(
                snapshot.capacity * 0.35,
                blended_cap - np.minimum(0.25 * blended_cap, beta_r * 0.45 * forecast.sigma_capacity),
            )
            eff_bg = np.minimum(
                eff_cap * 0.88,
                blended_bg + np.minimum(0.25 * eff_cap, beta_r * 0.45 * forecast.sigma_background),
            )
            eff_delay = blended_delay + np.minimum(15.0, beta_r * 0.35 * forecast.sigma_delay)
            eff_loss = np.clip(blended_loss + beta_r * 0.25 * forecast.sigma_loss, 0.0, 0.5)
        else:
            eff_cap, eff_bg, eff_delay, eff_loss = blended_cap, blended_bg, blended_delay, blended_loss

        # Поточні вже неактивні ребра гарантовано залишаються недоступними
        eff_avail = np.where(snapshot.available > 0.5, pred_avail, 0.0)
        return eff_cap, eff_bg, eff_delay, eff_loss, eff_avail, rel

    def _construct_ant_solution(
        self,
        ant_idx: int,
        snapshot: NetworkSnapshot,
        eff_cap: np.ndarray,
        eff_bg: np.ndarray,
        eff_delay: np.ndarray,
        eff_loss: np.ndarray,
        eff_avail_prob: np.ndarray,
        work_pheromones: np.ndarray,
    ) -> FlowAllocation:
        """Конструює розподіл потоків X^(a) однією мурахою з урахуванням S_k-розщеплення."""
        w = self.ant_weights[ant_idx]
        alpha = self.aco_cfg.alpha
        beta = self.aco_cfg.beta
        xi = self.aco_cfg.local_evap_xi
        tau_min = self.aco_cfg.tau_min
        theta_max = snapshot.theta_max

        flows = snapshot.flows
        order = self.rng.permutation(len(flows))
        edge_loads = eff_bg.copy()
        allocation: FlowAllocation = {}

        # Попередні оцінки ризику відмови ребра для штрафування в евристиці
        avail_factor = np.clip(eff_avail_prob, 0.05, 1.0)

        for idx in order:
            flow = flows[idx]
            cands = self._candidate_paths.get(flow.flow_id, [])
            if not cands:
                allocation[flow.flow_id] = []
                continue

            # Обчислення привабливості кожного кандидатного шляху
            n_c = len(cands)
            scores = np.zeros(n_c, dtype=np.float64)
            res_caps = np.zeros(n_c, dtype=np.float64)

            for ci, (_, eids) in enumerate(cands):
                # Геометричне середнє феромонів уздовж шляху за 3 критеріями
                tau_e = work_pheromones[:, eids]  # (3, len_p)
                tau_p = np.exp(np.mean(np.log(np.maximum(tau_e, 1e-6)), axis=1))
                tau_comb = float(np.prod(np.power(tau_p, w)))

                # Прогнозована затримка, втрати та залишкова ємність шляху при додаванні потоку
                trial_loads = edge_loads[eids] + flow.current_rate
                cap_e = eff_cap[eids]
                d_e, l_e, u_e = compute_edge_analytics(
                    edge_loads=trial_loads,
                    capacity=cap_e,
                    base_delay_ms=eff_delay[eids],
                    phys_loss=eff_loss[eids],
                    available=snapshot.available[eids],
                    buffer_sec=snapshot.buffer_sec,
                )
                path_delay = float(np.sum(d_e))
                path_loss_log = float(-np.sum(np.log(np.maximum(1.0 - l_e, 1e-6))))
                max_u = float(np.max(u_e))
                min_res = float(np.min(theta_max * cap_e - edge_loads[eids]))
                res_caps[ci] = max(min_res, 0.1)

                # Евристика η^(1), η^(2), η^(3)
                eta1 = 10.0 / (path_delay + 1.0)
                eta2 = 1.0 / (path_loss_log + 0.005)
                eta3 = max(0.02, 1.15 - max_u)
                # Штраф за перевищення θ_max та ризик прогнозованої відмови
                feas_pen = 1.0 if max_u <= theta_max else np.exp(-4.0 * (max_u - theta_max))
                rel_avail = float(np.prod(avail_factor[eids]))

                eta_comb = (eta1 ** w[0]) * (eta2 ** w[1]) * (eta3 ** w[2]) * feas_pen * rel_avail
                scores[ci] = (tau_comb ** alpha) * (max(eta_comb, 1e-9) ** beta)

            # Імовірнісний вибір до S_k маршрутів (без повторень)
            s_max = min(flow.max_splits, n_c)
            # Визначаємо, чи доцільне розщеплення (для bulk-потоків при високому навантаженні або для балансу)
            if s_max == 1:
                k_choose = 1
            else:
                best_ci = int(np.argmax(scores))
                if res_caps[best_ci] < flow.current_rate * 1.15 or self.rng.random() < 0.65:
                    k_choose = min(s_max, 2 if s_max == 2 else int(self.rng.choice([2, 3])))
                else:
                    k_choose = 1

            chosen_indices: List[int] = []
            rem_scores = scores.copy()
            for _ in range(k_choose):
                s_sum = float(np.sum(rem_scores))
                if s_sum <= 1e-15:
                    avail_idx = [i for i in range(n_c) if i not in chosen_indices]
                    if not avail_idx:
                        break
                    pick = int(self.rng.choice(avail_idx))
                else:
                    probs = rem_scores / s_sum
                    pick = int(self.rng.choice(n_c, p=probs))
                chosen_indices.append(pick)
                rem_scores[pick] = 0.0

            # Дискретно-квантований розподіл часток x_{k,p} (кратний 0.1, мінімум ε_min = 0.2)
            if len(chosen_indices) == 1:
                fracs = [1.0]
            else:
                caps_sel = np.array([res_caps[i] for i in chosen_indices], dtype=np.float64)
                raw = caps_sel / np.sum(caps_sel)
                # Квантування з кроком 0.1 та нижньою межею 0.2
                q = np.maximum(0.2, np.round(raw * 10.0) / 10.0)
                q /= np.sum(q)
                fracs = [float(x) for x in q]

            splits: List[Tuple[PathTuple, float]] = []
            for ci, frac in zip(chosen_indices, fracs):
                path_t, eids = cands[ci]
                splits.append((path_t, frac))
                vol = flow.current_rate * frac
                edge_loads[eids] += vol
                # Локальне випаровування феромону (ACS-style) для диверсифікації всередині ітерації
                work_pheromones[:, eids] = (1.0 - xi) * work_pheromones[:, eids] + xi * tau_min

            allocation[flow.flow_id] = splits

        return allocation

    def _repair_allocation(
        self,
        allocation: FlowAllocation,
        snapshot: NetworkSnapshot,
        eff_cap: np.ndarray,
        eff_bg: np.ndarray,
    ) -> FlowAllocation:
        """
        Оператор ремонту: якщо якесь ребро перевищує θ_max * C_e, перенаправляє
        потоки з перевантаженого ребра на найменш завантажені альтернативні маршрути.
        """
        edge_to_id = snapshot.topology.edge_to_id
        theta_max = snapshot.theta_max
        edge_loads = eff_bg.copy()

        for flow in snapshot.flows:
            for path, frac in allocation.get(flow.flow_id, []):
                eids = path_to_edge_ids(path, edge_to_id)
                edge_loads[eids] += flow.current_rate * frac

        cap_limit = np.where(snapshot.available > 0.5, theta_max * eff_cap, 0.0)
        if not np.any(edge_loads > cap_limit + 1e-6):
            return allocation

        repaired = {fid: list(sp) for fid, sp in allocation.items()}
        for _ in range(3):
            overloaded = np.where((snapshot.available > 0.5) & (edge_loads > cap_limit + 1e-6))[0]
            if len(overloaded) == 0:
                break
            worst_eid = int(overloaded[np.argmax(edge_loads[overloaded] - cap_limit[overloaded])])

            # Шукаємо найбільший потік, що проходить через worst_eid
            candidates_to_move = []
            for flow in snapshot.flows:
                for p, frac in repaired.get(flow.flow_id, []):
                    eids = path_to_edge_ids(p, edge_to_id)
                    if worst_eid in eids:
                        candidates_to_move.append((flow.current_rate * frac, flow, p, eids, frac))
            if not candidates_to_move:
                break
            candidates_to_move.sort(key=lambda item: item[0], reverse=True)

            moved = False
            for _, flow, old_p, old_eids, old_frac in candidates_to_move[:4]:
                alt_cands = self._candidate_paths.get(flow.flow_id, [])
                best_alt = None
                best_max_u = float("inf")
                for alt_p, alt_eids in alt_cands:
                    if worst_eid in alt_eids:
                        continue
                    u_alt = float(np.max((edge_loads[alt_eids] + flow.current_rate * old_frac) / np.maximum(eff_cap[alt_eids], 1e-6)))
                    if u_alt < best_max_u:
                        best_max_u = u_alt
                        best_alt = (alt_p, alt_eids)

                if best_alt is not None and best_max_u < edge_loads[worst_eid] / max(eff_cap[worst_eid], 1e-6):
                    alt_p, alt_eids = best_alt
                    vol = flow.current_rate * old_frac
                    edge_loads[old_eids] -= vol
                    edge_loads[alt_eids] += vol
                    # Оновлюємо список шляхів потоку (об'єднуючи однакові маршрути)
                    new_map: Dict[PathTuple, float] = {}
                    for p, f in repaired[flow.flow_id]:
                        target_p = alt_p if p == old_p else p
                        new_map[target_p] = new_map.get(target_p, 0.0) + f
                    repaired[flow.flow_id] = list(new_map.items())
                    moved = True
                    break
            if not moved:
                break
        return repaired

    def _update_pheromones(
        self,
        snapshot: NetworkSnapshot,
        eff_cap: np.ndarray,
        eff_bg: np.ndarray,
        eff_delay: np.ndarray,
        eff_avail_prob: np.ndarray,
        reliability: np.ndarray,
    ) -> None:
        """
        Механізм адаптації феромонної пам'яті (Теоретичне завдання 4):
          - індикатор прогнозованої деградації D_e^pred;
          - адаптивне випаровування ρ_e^eff із масштабуванням надійністю γ_e(t);
          - жорстке зниження при прогнозованій відмові;
          - збереження стабільних ребер архіву (ρ_min);
          - демпфоване елітарне підсилення Φ_e(t);
          - контроль ентропії та згладжування феромонів (PTS).
        """
        cfg = self.aco_cfg
        m = snapshot.topology.n_edges

        # Оцінка прогнозованого завантаження з поточних найкращих розв'язків архіву
        if self.archive.entries:
            mean_loads = np.mean([e.evaluation.edge_loads for e in self.archive.entries], axis=0)
            archive_mask = np.any([e.used_edges for e in self.archive.entries], axis=0)
        else:
            mean_loads = eff_bg.copy()
            archive_mask = np.zeros(m, dtype=bool)

        pred_util = np.where(snapshot.available > 0.5, mean_loads / np.maximum(eff_cap, 1e-6), 1.5)

        if self.use_prediction and self.use_adaptive_evap:
            # Індикатор прогнозованої деградації D_e^pred ∈ [0, 1]
            d_overload = np.clip((pred_util - cfg.u_crit) / max(1.0 - cfg.u_crit, 0.05), 0.0, 1.0)
            d_delay = np.clip((eff_delay - snapshot.base_delay_ms) / (snapshot.base_delay_ms + 1.0), 0.0, 1.0)
            d_unavail = np.clip(1.0 - eff_avail_prob, 0.0, 1.0)
            degradation = np.clip(0.45 * d_overload + 0.25 * d_delay + 0.30 * d_unavail, 0.0, 1.0)

            gamma = reliability if self.use_reliability else np.ones(m, dtype=np.float64)
            rho_eff = np.clip(cfg.rho_base + gamma * cfg.psi_evap * degradation, cfg.rho_min, cfg.rho_max)

            # Збереження феромону на стабільно перспективних маршрутах
            stable_mask = archive_mask & (degradation < 0.05) & (gamma >= cfg.gamma_stab)
            rho_eff = np.where(stable_mask, cfg.rho_min, rho_eff)

            # Демпфування підсилення Φ_e(t)
            phi_damp = np.clip(1.0 - gamma * degradation, 0.15, 1.0)
        else:
            degradation = np.zeros(m, dtype=np.float64)
            gamma = np.zeros(m, dtype=np.float64)
            rho_eff = np.full(m, cfg.rho_base, dtype=np.float64)
            phi_damp = np.ones(m, dtype=np.float64)

        # 1. Випаровування
        self.pheromones *= (1.0 - rho_eff)[None, :]

        # 2. Елітарне підсилення з архіву Парето
        if self.archive.entries:
            objs = self.archive.objective_matrix()
            # Нормування критеріїв усередині архіву
            mins = np.min(objs, axis=0)
            maxs = np.max(objs, axis=0)
            spans = np.maximum(maxs - mins, 1e-6)

            delta_tau = np.zeros((3, m), dtype=np.float64)
            for idx, entry in enumerate(self.archive.entries):
                norm_v = (objs[idx] - mins) / spans
                # Чим менше значення критерію, тим сильніший внесок
                contrib = 1.0 / (0.25 + norm_v)
                used = entry.used_edges.astype(np.float64)
                for j in range(3):
                    delta_tau[j] += contrib[j] * used
            delta_tau /= len(self.archive.entries)
            self.pheromones += phi_damp[None, :] * delta_tau

        # 3. Примусове скидання при надійно прогнозованій або фактичній недоступності
        if self.use_prediction and self.use_adaptive_evap:
            imminent_fail = (eff_avail_prob < cfg.pi_crit) & (gamma > cfg.gamma_crit)
            self.pheromones[:, imminent_fail] = cfg.tau_min
        self.pheromones[:, snapshot.available < 0.5] = cfg.tau_min

        # 4. Обмеження MMAS [τ_min, τ_max]
        self.pheromones = np.clip(self.pheromones, cfg.tau_min, cfg.tau_max)

        # 5. Контроль ентропії розподілу феромонів (антистагнація PTS)
        entropies = []
        for u in range(snapshot.topology.n_nodes):
            out_eids = [eid for _, eid in snapshot.topology.adj_out[u] if snapshot.available[eid] > 0.5]
            if len(out_eids) < 2:
                continue
            vals = np.mean(self.pheromones[:, out_eids], axis=0)
            probs = vals / np.sum(vals)
            h_norm = float(-np.sum(probs * np.log(probs + 1e-12)) / np.log(len(out_eids)))
            entropies.append(h_norm)

        if entropies and float(np.mean(entropies)) < cfg.entropy_threshold:
            self.pheromones = self.pheromones + cfg.pts_delta * (cfg.tau_max - self.pheromones)
            self.pheromones = np.clip(self.pheromones, cfg.tau_min, cfg.tau_max)

    def _select_working_allocation(
        self,
        snapshot: NetworkSnapshot,
        eff_cap: np.ndarray,
        eff_bg: np.ndarray,
        eff_delay: np.ndarray,
        eff_loss: np.ndarray,
    ) -> Tuple[FlowAllocation, np.ndarray]:
        """
        Триетапний вибір робочого розподілу потоків із архіву Парето:
          1) фільтрація за порогами SLA;
          2) доповнена скаляризація Чебишова за пріоритетами адміністратора μ_adm;
          3) гістерезис переконфігурації для запобігання route flapping.
        """
        if not self.archive.entries:
            fallback: FlowAllocation = {}
            for fl in snapshot.flows:
                cands = self._candidate_paths.get(fl.flow_id, [])
                fallback[fl.flow_id] = [(cands[0][0], 1.0)] if cands else []
            ev = evaluate_objectives(
                fallback, snapshot.flows, snapshot.topology,
                eff_cap, eff_bg, eff_delay, eff_loss, snapshot.available,
                snapshot.theta_max, snapshot.buffer_sec,
            )
            return fallback, ev.vector

        cfg = self.mcdm_cfg
        mu = np.asarray(cfg.admin_weights, dtype=np.float64)
        mu = mu / np.sum(mu)
        sla = np.array([cfg.sla_delay_ms, cfg.sla_loss, cfg.sla_mlu], dtype=np.float64)

        entries = self.archive.entries
        objs = self.archive.objective_matrix()

        # Етап 1: SLA-фільтрація (пріоритет допустимим розв'язкам у межах SLA)
        sla_idx = [
            i for i, e in enumerate(entries)
            if e.evaluation.feasible and np.all(objs[i] <= sla)
        ]
        if not sla_idx:
            feas_idx = [i for i, e in enumerate(entries) if e.evaluation.feasible]
            pool_idx = feas_idx if feas_idx else list(range(len(entries)))
        else:
            pool_idx = sla_idx

        # Точки ідеалу (Utopia) та надіру (Nadir) для нормування
        utopia = np.min(objs, axis=0)
        nadir = np.max(objs, axis=0)
        span = np.maximum(nadir - utopia, np.array([5.0, 0.005, 0.05]))

        def _tchebycheff_score(vec: np.ndarray) -> float:
            norm_v = np.maximum(0.0, (vec - utopia) / span)
            weighted = mu * norm_v
            return float(np.max(weighted) + cfg.aug_eps * np.sum(weighted))

        # Етап 2: найкращий кандидат за Чебишовим
        best_idx = min(pool_idx, key=lambda i: _tchebycheff_score(objs[i]))
        cand_entry = entries[best_idx]
        cand_score = _tchebycheff_score(objs[best_idx])

        # Етап 3: гістерезис переконфігурації (якщо попередній розв'язок досі допустимий)
        if self.use_hysteresis and self.prev_allocation is not None:
            prev_eval = evaluate_objectives(
                self.prev_allocation, snapshot.flows, snapshot.topology,
                eff_cap, eff_bg, eff_delay, eff_loss, snapshot.available,
                snapshot.theta_max, snapshot.buffer_sec,
            )
            if prev_eval.feasible:
                prev_score = _tchebycheff_score(prev_eval.vector)
                _, churn_vol = compute_route_churn(self.prev_allocation, cand_entry.allocation, snapshot.flows)
                threshold = cfg.hysteresis_delta + cfg.switch_penalty_lambda * churn_vol
                if (prev_score - cand_score) <= threshold:
                    return self.prev_allocation, prev_eval.vector

        return cand_entry.allocation, cand_entry.evaluation.vector

    def compute_routes(self, snapshot: NetworkSnapshot) -> FlowAllocation:
        """Головний цикл оптимізації P-MOACO на епосі t."""
        self._refresh_candidate_paths(snapshot)
        edge_to_id = snapshot.topology.edge_to_id
        m = snapshot.topology.n_edges

        # 1. Прогнозування екзогенного стану ребер
        forecast = self.predictor.predict(snapshot.exogenous_history) if self.use_prediction else None
        eff_cap, eff_bg, eff_delay, eff_loss, eff_avail_prob, rel = self._aggregate_forecast(snapshot, forecast)

        # 2. Ревалідація попереднього архіву на поточному (прогнозованому) графі
        prev_entries = list(self.archive.entries)
        self.archive.clear()
        for entry in prev_entries:
            ev = evaluate_objectives(
                entry.allocation, snapshot.flows, snapshot.topology,
                eff_cap, eff_bg, eff_delay, eff_loss, snapshot.available,
                snapshot.theta_max, snapshot.buffer_sec,
            )
            if ev.feasible:
                self.archive.update(ArchiveEntry(entry.allocation, ev, entry.used_edges))

        # 3. Ітеративний пошук мурашиної колонії
        for _ in range(self.aco_cfg.n_iterations):
            work_pheromones = self.pheromones.copy()
            for ant_idx in range(self.aco_cfg.n_ants):
                alloc = self._construct_ant_solution(
                    ant_idx=ant_idx,
                    snapshot=snapshot,
                    eff_cap=eff_cap,
                    eff_bg=eff_bg,
                    eff_delay=eff_delay,
                    eff_loss=eff_loss,
                    eff_avail_prob=eff_avail_prob,
                    work_pheromones=work_pheromones,
                )
                alloc = self._repair_allocation(alloc, snapshot, eff_cap, eff_bg)
                ev = evaluate_objectives(
                    alloc, snapshot.flows, snapshot.topology,
                    eff_cap, eff_bg, eff_delay, eff_loss, snapshot.available,
                    snapshot.theta_max, snapshot.buffer_sec,
                )
                used = np.zeros(m, dtype=bool)
                for sp in alloc.values():
                    for p, f in sp:
                        if f > 0.0:
                            used[path_to_edge_ids(p, edge_to_id)] = True
                self.archive.update(ArchiveEntry(alloc, ev, used))

            self._update_pheromones(snapshot, eff_cap, eff_bg, eff_delay, eff_avail_prob, rel)

        # 4. Вибір робочого розподілу та фіксація метрик Парето-фронту
        chosen_alloc, chosen_vec = self._select_working_allocation(
            snapshot, eff_cap, eff_bg, eff_delay, eff_loss
        )
        self.prev_allocation = chosen_alloc
        objs = self.archive.objective_matrix()
        self.last_archive_objectives = objs
        self.last_selected_objective = chosen_vec
        self.last_hypervolume = compute_hypervolume_3d(objs)
        return chosen_alloc

    def on_link_failure(
        self,
        failed_edge_ids: List[int],
        snapshot: NetworkSnapshot,
        current_allocation: FlowAllocation,
    ) -> FlowAllocation:
        """
        Дворівнева аварійна перемаршрутизація (Fast Reroute + скидання феромонів):
          1) Миттєве скидання феромонів на відмовлених ребрах до τ_min;
          2) Пошук готового недомінованого розв'язку в архіві A(t), що не зачіпає відмову;
          3) Якщо такого немає — миттєвий перехід уражених потоків на резервні реберно-незалежні
             кандидатні маршрути або локальний обхід за Дейкстрою.
        """
        failed_set = set(failed_edge_ids)
        self.pheromones[:, failed_edge_ids] = self.aco_cfg.tau_min
        self._cached_avail_key = None  # Інвалідація кешу шляхів

        # Спроба миттєвого перемикання на валідний розв'язок із поточного архіву Парето
        valid_from_archive = [
            e for e in self.archive.entries
            if not any(e.used_edges[eid] for eid in failed_edge_ids)
        ]
        if valid_from_archive:
            mu = np.asarray(self.mcdm_cfg.admin_weights, dtype=np.float64)
            best_e = min(valid_from_archive, key=lambda e: float(np.dot(mu, e.evaluation.vector / np.array([100.0, 0.1, 1.0]))))
            self.prev_allocation = best_e.allocation
            return best_e.allocation

        # Інакше — швидкий локальний ремонт лише уражених потоків із кешованих резервних шляхів
        edge_to_id = snapshot.topology.edge_to_id
        updated: FlowAllocation = {}
        for flow in snapshot.flows:
            splits = current_allocation.get(flow.flow_id, [])
            surviving = [
                (p, frac) for p, frac in splits
                if not any(eid in failed_set for eid in path_to_edge_ids(p, edge_to_id))
            ]
            if len(surviving) == len(splits) and splits:
                updated[flow.flow_id] = splits
            elif surviving:
                # Перерозподіляємо весь потік на вцілілі гілки розщеплення
                s_tot = sum(f for _, f in surviving)
                updated[flow.flow_id] = [(p, f / s_tot) for p, f in surviving]
            else:
                # Шукаємо чистий маршрут у кандидатних шляхах або через швидкий Дейкстра
                alt = None
                for cand_p, cand_eids in self._candidate_paths.get(flow.flow_id, []):
                    if not any(eid in failed_set for eid in cand_eids):
                        alt = cand_p
                        break
                if alt is None:
                    alt = fast_dijkstra(
                        snapshot.topology, flow.src, flow.dst,
                        snapshot.available, snapshot.base_delay_ms,
                    )
                updated[flow.flow_id] = [(alt, 1.0)] if alt is not None else []

        self.prev_allocation = updated
        return updated
