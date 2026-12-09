"""Єдиний інтерфейс маршрутизаторів, структури даних стану та оцінювач критеріїв MOO."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import heapq
from typing import Dict, List, Optional, Tuple
import networkx as nx
import numpy as np

from src.simulator.topology import NetworkTopology

# Розподіл потоків X(t): flow_id -> [(шлях як кортеж вузлів, частка x_{k,p}), ...]
PathTuple = Tuple[int, ...]
FlowAllocation = Dict[int, List[Tuple[PathTuple, float]]]


@dataclass
class FlowSpec:
    """Специфікація керованого мережевого потоку k = (s_k, r_k, λ_k, QoS_k)."""

    flow_id: int
    src: int
    dst: int
    base_rate: float        # Базова інтенсивність передавання (Mbps)
    current_rate: float     # Поточна інтенсивність λ_k(t) (Mbps)
    max_splits: int         # Обмеження розщеплення S_k (1 для real-time, 2-3 для bulk)
    qos_class: str          # "realtime" або "bulk"
    max_delay_ms: float     # D_k^max
    max_loss: float         # P_k^max


@dataclass
class NetworkSnapshot:
    """Знімок спостережуваного стану мережі на початку епохи t."""

    epoch: int
    topology: NetworkTopology
    flows: List[FlowSpec]
    available: np.ndarray             # a_e(t) ∈ {0, 1}
    capacity: np.ndarray              # C_e(t) (Mbps)
    background_traffic: np.ndarray    # b_e(t) (Mbps)
    base_delay_ms: np.ndarray         # d_e^base(t) (ms)
    phys_loss: np.ndarray             # p_e^phys(t)
    observed_delay_ms: np.ndarray     # Повна виміряна затримка на попередній епосі
    observed_loss: np.ndarray         # Повна виміряна ймовірність втрат
    observed_utilization: np.ndarray  # Виміряне завантаження f_e / C_e
    # Історія строго екзогенних ознак: shape (T_hist, m, 5)
    # канали: [capacity, background_traffic, base_delay_ms, phys_loss, available]
    exogenous_history: np.ndarray
    theta_max: float = 0.95
    buffer_sec: float = 0.08


@dataclass
class ObjectiveEvaluation:
    """Результат аналітичного оцінювання вектора критеріїв F(X) = (F1, F2, F3)."""

    f1_delay_ms: float      # Середньозважена затримка F_1
    f2_loss: float          # Середня частка втрат F_2
    f3_mlu: float           # Максимальне завантаження з'єднань F_3 (MLU)
    feasible: bool          # Чи виконані жорсткі обмеження пропускної здатності та доступності
    overload_penalty: float # Сумарне перевищення θ_max * C_e (для плавної деградації)
    edge_loads: np.ndarray  # Сумарні потоки f_e на ребрах

    @property
    def vector(self) -> np.ndarray:
        return np.array([self.f1_delay_ms, self.f2_loss, self.f3_mlu], dtype=np.float64)


def path_to_edge_ids(path: PathTuple, edge_to_id: Dict[Tuple[int, int], int]) -> List[int]:
    """Перетворює послідовність вузлів шляху у список ідентифікаторів ребер."""
    return [edge_to_id[(path[i], path[i + 1])] for i in range(len(path) - 1)]


def fast_dijkstra(
    topology: NetworkTopology,
    src: int,
    dst: int,
    available: np.ndarray,
    edge_weights: Optional[np.ndarray] = None,
) -> Optional[PathTuple]:
    """
    Швидкий алгоритм Дейкстри на списку суміжності topology.adj_out
    з урахуванням бінарної доступності ребер available[eid] > 0.5.
    """
    if src == dst:
        return (src,)

    weights = topology.base_delay_ms if edge_weights is None else edge_weights
    n = topology.n_nodes
    dist = [float("inf")] * n
    prev = [-1] * n
    dist[src] = 0.0
    heap: List[Tuple[float, int]] = [(0.0, src)]
    adj_out = topology.adj_out

    while heap:
        d_u, u = heapq.heappop(heap)
        if d_u > dist[u]:
            continue
        if u == dst:
            break
        for v, eid in adj_out[u]:
            if available[eid] <= 0.5:
                continue
            w = float(weights[eid])
            if w < 1e-9:
                w = 1e-9
            nd = d_u + w
            if nd < dist[v]:
                dist[v] = nd
                prev[v] = u
                heapq.heappush(heap, (nd, v))

    if prev[dst] == -1:
        return None

    path: List[int] = []
    cur = dst
    while cur != -1:
        path.append(cur)
        cur = prev[cur]
    path.reverse()
    return tuple(path)


def compute_k_diverse_paths(
    topology: NetworkTopology,
    src: int,
    dst: int,
    available: np.ndarray,
    k: int = 6,
    base_weights: Optional[np.ndarray] = None,
    penalty_factor: float = 2.4,
) -> List[PathTuple]:
    """
    Генерує до k реберно-різноманітних простих шляхів за методом ітеративного
    штрафування використаних ребер (Iterative Penalty Dijkstra).
    """
    w = (
        topology.base_delay_ms.astype(np.float64).copy()
        if base_weights is None
        else np.asarray(base_weights, dtype=np.float64).copy()
    )
    w = np.maximum(w, 1e-6)
    edge_to_id = topology.edge_to_id

    paths: List[PathTuple] = []
    seen = set()
    max_attempts = max(k * 3, k + 4)

    for _ in range(max_attempts):
        if len(paths) >= k:
            break
        p = fast_dijkstra(topology, src, dst, available, w)
        if p is None:
            break
        if p not in seen:
            seen.add(p)
            paths.append(p)
        for eid in path_to_edge_ids(p, edge_to_id):
            w[eid] *= penalty_factor

    if len(paths) < k and len(paths) > 0:
        extra = compute_k_shortest_paths(
            topology=topology,
            src=src,
            dst=dst,
            available=available,
            k=k + 2,
            edge_weights=base_weights,
        )
        for p in extra:
            if p not in seen:
                seen.add(p)
                paths.append(p)
                if len(paths) >= k:
                    break

    return paths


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
    norm = np.asarray(objectives, dtype=np.float64) / np.maximum(ref, 1e-9)
    mask = np.all((norm >= 0.0) & (norm < 1.0), axis=1)
    pts = norm[mask]
    if len(pts) == 0:
        return 0.0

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


def compute_edge_analytics(
    edge_loads: np.ndarray,
    capacity: np.ndarray,
    base_delay_ms: np.ndarray,
    phys_loss: np.ndarray,
    available: np.ndarray,
    buffer_sec: float = 0.08,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Обчислює ендогенну затримку d_e(f_e), ймовірність втрат p_e(f_e) та завантаження u_e.
    Модель узгоджена з M/M/1-апроксимацією (Розділ 2.1) та обмеженням буфера B_e.
    """
    eps_c = 1e-6
    safe_cap = np.where(available > 0.5, np.maximum(capacity, eps_c), eps_c)
    util = np.where(available > 0.5, edge_loads / safe_cap, 2.0)

    burst_packet_mb = 0.06  # 5 пакетів по 1500 байт
    max_queue_ms = buffer_sec * 1000.0

    residual = np.maximum(safe_cap - edge_loads, 0.01 * safe_cap)
    q_delay_ms = np.minimum(max_queue_ms, (burst_packet_mb / residual) * 1000.0)
    overload_ms = np.maximum(0.0, util - 1.0) * max_queue_ms * 2.0
    total_delay_ms = np.where(
        available > 0.5,
        base_delay_ms + q_delay_ms + overload_ms,
        1e4,
    )

    pre_drop = np.where(util > 0.85, 0.12 * np.exp(-12.0 * np.maximum(0.0, 1.0 - util)), 0.0)
    overflow_drop = np.where(util > 1.0, (util - 1.0) / np.maximum(util, 1.0), 0.0)
    drop_prob = np.clip(np.maximum(pre_drop, overflow_drop), 0.0, 1.0)

    total_loss = np.where(
        available > 0.5,
        1.0 - (1.0 - phys_loss) * (1.0 - drop_prob),
        1.0,
    )
    return total_delay_ms, total_loss, util


def evaluate_objectives(
    allocation: FlowAllocation,
    flows: List[FlowSpec],
    topology: NetworkTopology,
    capacity: np.ndarray,
    background_traffic: np.ndarray,
    base_delay_ms: np.ndarray,
    phys_loss: np.ndarray,
    available: np.ndarray,
    theta_max: float = 0.95,
    buffer_sec: float = 0.08,
) -> ObjectiveEvaluation:
    """
    Обчислює вектор критеріїв F(X) = (F1, F2, F3) та перевіряє обмеження задачі.
    """
    edge_loads = background_traffic.astype(np.float64).copy()
    edge_to_id = topology.edge_to_id
    feasible = True

    flow_paths_eids: List[Tuple[FlowSpec, List[Tuple[List[int], float]]]] = []
    for flow in flows:
        splits = allocation.get(flow.flow_id, [])
        if not splits or len(splits) > flow.max_splits:
            feasible = False
        frac_sum = sum(frac for _, frac in splits)
        if abs(frac_sum - 1.0) > 1e-3:
            feasible = False

        parsed_splits: List[Tuple[List[int], float]] = []
        for path, frac in splits:
            if frac <= 0.0:
                continue
            eids = path_to_edge_ids(path, edge_to_id)
            parsed_splits.append((eids, frac))
            flow_vol = flow.current_rate * frac
            for eid in eids:
                edge_loads[eid] += flow_vol
                if available[eid] < 0.5:
                    feasible = False
        flow_paths_eids.append((flow, parsed_splits))

    delay_e, loss_e, util_e = compute_edge_analytics(
        edge_loads=edge_loads,
        capacity=capacity,
        base_delay_ms=base_delay_ms,
        phys_loss=phys_loss,
        available=available,
        buffer_sec=buffer_sec,
    )

    cap_limit = np.where(available > 0.5, theta_max * capacity, 0.0)
    excess = np.maximum(0.0, edge_loads - cap_limit)
    overload_penalty = float(np.sum(excess / np.maximum(capacity, 1.0)))
    if np.any(excess > 1e-6):
        feasible = False

    total_lambda = sum(f.current_rate for f in flows) + 1e-9
    f1_sum = 0.0
    f2_sum = 0.0

    for flow, parsed_splits in flow_paths_eids:
        if not parsed_splits:
            f1_sum += flow.current_rate * 1e4
            f2_sum += flow.current_rate * 1.0
            continue
        for eids, frac in parsed_splits:
            path_delay = float(np.sum(delay_e[eids]))
            path_survival = float(np.prod(1.0 - loss_e[eids]))
            path_loss = 1.0 - path_survival
            weight = flow.current_rate * frac
            f1_sum += weight * path_delay
            f2_sum += weight * path_loss

    active_mask = available > 0.5
    f3_mlu = float(np.max(util_e[active_mask])) if np.any(active_mask) else 2.0

    return ObjectiveEvaluation(
        f1_delay_ms=f1_sum / total_lambda,
        f2_loss=f2_sum / total_lambda,
        f3_mlu=f3_mlu,
        feasible=feasible,
        overload_penalty=overload_penalty,
        edge_loads=edge_loads,
    )


def compute_k_shortest_paths(
    topology: NetworkTopology,
    src: int,
    dst: int,
    available: np.ndarray,
    k: int = 6,
    edge_weights: Optional[np.ndarray] = None,
) -> List[PathTuple]:
    """
    Знаходить до k найкоротших простих шляхів (алгоритм Єна) на активному підграфі.
    """
    g = nx.DiGraph()
    g.add_nodes_from(range(topology.n_nodes))
    for eid, (u, v) in enumerate(topology.edges):
        if available[eid] > 0.5:
            w = float(edge_weights[eid]) if edge_weights is not None else float(topology.base_delay_ms[eid])
            g.add_edge(u, v, weight=max(w, 1e-6))

    paths: List[PathTuple] = []
    try:
        gen = nx.shortest_simple_paths(g, src, dst, weight="weight")
        for p in gen:
            paths.append(tuple(p))
            if len(paths) >= k:
                break
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        pass
    return paths


def compute_route_churn(
    prev_alloc: Optional[FlowAllocation],
    curr_alloc: FlowAllocation,
    flows: List[FlowSpec],
) -> Tuple[float, float]:
    """
    Обчислює частоту перемаршрутизації:
      - churn_flow: частка потоків, чий розподіл маршрутів змінився;
      - churn_vol: частка перенаправленого обсягу трафіку.
    """
    if prev_alloc is None:
        return 0.0, 0.0

    changed_flows = 0
    shifted_vol = 0.0
    total_vol = sum(f.current_rate for f in flows) + 1e-9

    for flow in flows:
        p_prev = dict(prev_alloc.get(flow.flow_id, []))
        p_curr = dict(curr_alloc.get(flow.flow_id, []))
        all_paths = set(p_prev.keys()) | set(p_curr.keys())
        diff = sum(abs(p_curr.get(p, 0.0) - p_prev.get(p, 0.0)) for p in all_paths)
        if diff > 1e-3:
            changed_flows += 1
            shifted_vol += 0.5 * flow.current_rate * diff

    churn_flow = changed_flows / max(len(flows), 1)
    churn_vol = shifted_vol / total_vol
    return churn_flow, churn_vol


class BaseRouter(ABC):
    """Абстрактний базовий клас для всіх алгоритмів маршрутизації."""

    name: str = "BaseRouter"

    def reset(self, topology: NetworkTopology, rng: np.random.Generator) -> None:
        """Скидання внутрішнього стану маршрутизатора перед новим експериментом."""
        self.topology = topology
        self.rng = rng
        self.prev_allocation: Optional[FlowAllocation] = None

    @abstractmethod
    def compute_routes(self, snapshot: NetworkSnapshot) -> FlowAllocation:
        """Обчислення розподілу потоків X(t) на початку епохи t."""
        raise NotImplementedError

    def on_link_failure(
        self,
        failed_edge_ids: List[int],
        snapshot: NetworkSnapshot,
        current_allocation: FlowAllocation,
    ) -> FlowAllocation:
        """
        Базовий обробник раптової відмови ребер (перебудова уражених потоків через Дейкстру).
        Спеціалізовані алгоритми (P-MOACO) перевизначають цей метод для Fast Reroute з архіву.
        """
        failed_set = set(failed_edge_ids)
        edge_to_id = snapshot.topology.edge_to_id
        updated: FlowAllocation = {}

        for flow in snapshot.flows:
            splits = current_allocation.get(flow.flow_id, [])
            is_affected = False
            for path, _ in splits:
                eids = path_to_edge_ids(path, edge_to_id)
                if any(eid in failed_set for eid in eids):
                    is_affected = True
                    break

            if not is_affected and splits:
                updated[flow.flow_id] = splits
            else:
                alt = fast_dijkstra(
                    snapshot.topology,
                    flow.src,
                    flow.dst,
                    snapshot.available,
                    snapshot.base_delay_ms,
                )
                updated[flow.flow_id] = [(alt, 1.0)] if alt is not None else []
        return updated
