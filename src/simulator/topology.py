"""Генератор динамічних SDN/магістральних топологій із гарантованою 2-зв'язністю."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import networkx as nx
import numpy as np


@dataclass
class NetworkTopology:
    """Структуроване представлення орієнтованого графа G = (V, E)."""

    n_nodes: int
    n_edges: int
    edges: List[Tuple[int, int]]
    edge_to_id: Dict[Tuple[int, int], int]
    adj_out: List[List[Tuple[int, int]]]  # node -> [(neighbor, edge_id), ...]
    positions: np.ndarray                 # (n_nodes, 2) координати для візуалізації
    nominal_capacity: np.ndarray          # (n_edges,) C_e^0 (Mbps)
    base_delay_ms: np.ndarray             # (n_edges,) d_e^base (ms)
    base_phys_loss: np.ndarray            # (n_edges,) p_e^phys
    nx_graph: nx.DiGraph


def _ensure_two_edge_connected(g: nx.Graph, pos: np.ndarray) -> nx.Graph:
    """Додає мінімальну кількість ребер, щоб граф був зв'язним і не мав мостів."""
    while not nx.is_connected(g):
        comps = list(nx.connected_components(g))
        c0 = list(comps[0])
        c1 = list(comps[1])
        best_pair = min(
            ((u, v) for u in c0 for v in c1),
            key=lambda p: float(np.linalg.norm(pos[p[0]] - pos[p[1]])),
        )
        g.add_edge(*best_pair)

    for _ in range(g.number_of_nodes() * 2):
        bridges = list(nx.bridges(g))
        if not bridges:
            break
        u, v = bridges[0]
        g_tmp = g.copy()
        g_tmp.remove_edge(u, v)
        comps = list(nx.connected_components(g_tmp))
        c0, c1 = list(comps[0]), list(comps[1])
        candidates = [
            (a, b) for a in c0 for b in c1 if not g.has_edge(a, b)
        ]
        if not candidates:
            break
        best_pair = min(
            candidates,
            key=lambda p: float(np.linalg.norm(pos[p[0]] - pos[p[1]])),
        )
        g.add_edge(*best_pair)
    return g


def generate_topology(
    n_nodes: int,
    topology_type: str,
    rng: np.random.Generator,
) -> NetworkTopology:
    """
    Генерує орієнтовану магістральну мережу (кожен двосторонній лінк -> 2 орієнтовані дуги).

    Параметри:
        n_nodes: кількість вузлів-маршрутизаторів |V|.
        topology_type: "waxman" (просторова модель) або "barabasi_albert" (хабова модель).
        rng: ізольований генератор випадкових чисел (rng_topo).
    """
    pos = rng.uniform(0.0, 100.0, size=(n_nodes, 2))

    if topology_type == "waxman":
        g_undir = nx.Graph()
        g_undir.add_nodes_from(range(n_nodes))
        L = float(np.sqrt(2.0) * 100.0)
        beta_w = 0.35
        alpha_w = min(0.85, max(0.28, 7.5 / max(n_nodes, 10)))
        for u in range(n_nodes):
            for v in range(u + 1, n_nodes):
                dist = float(np.linalg.norm(pos[u] - pos[v]))
                prob = alpha_w * np.exp(-dist / (beta_w * L))
                if rng.random() < prob:
                    g_undir.add_edge(u, v)
        g_undir = _ensure_two_edge_connected(g_undir, pos)
    elif topology_type == "barabasi_albert":
        seed_int = int(rng.integers(0, 2**31 - 1))
        g_undir = nx.barabasi_albert_graph(n_nodes, m=2, seed=seed_int)
        g_undir = _ensure_two_edge_connected(g_undir, pos)
    else:
        raise ValueError(f"Невідомий тип топології: {topology_type}")

    edges: List[Tuple[int, int]] = []
    edge_to_id: Dict[Tuple[int, int], int] = {}
    adj_out: List[List[Tuple[int, int]]] = [[] for _ in range(n_nodes)]

    cap_list: List[float] = []
    delay_list: List[float] = []
    loss_list: List[float] = []

    degrees = dict(g_undir.degree())
    max_deg = max(degrees.values()) if degrees else 1

    nx_di = nx.DiGraph()
    nx_di.add_nodes_from(range(n_nodes))

    for u, v in sorted(g_undir.edges()):
        dist = float(np.linalg.norm(pos[u] - pos[v]))
        d_prop = 1.5 + 0.12 * dist
        hub_factor = 0.5 * (degrees[u] + degrees[v]) / max_deg
        c_nom = float(rng.choice([80.0, 100.0, 120.0, 150.0, 200.0]))
        if hub_factor > 0.65:
            c_nom = max(c_nom, 150.0)
        p_phys = float(rng.uniform(0.0002, 0.0015))

        for a, b in ((u, v), (v, u)):
            eid = len(edges)
            edges.append((a, b))
            edge_to_id[(a, b)] = eid
            adj_out[a].append((b, eid))

            d_base = d_prop + float(rng.uniform(0.2, 0.8))
            p_dir = p_phys * float(rng.uniform(0.85, 1.15))

            cap_list.append(c_nom)
            delay_list.append(d_base)
            loss_list.append(p_dir)
            nx_di.add_edge(a, b, edge_id=eid, base_delay=d_base, capacity=c_nom)

    return NetworkTopology(
        n_nodes=n_nodes,
        n_edges=len(edges),
        edges=edges,
        edge_to_id=edge_to_id,
        adj_out=adj_out,
        positions=pos,
        nominal_capacity=np.asarray(cap_list, dtype=np.float64),
        base_delay_ms=np.asarray(delay_list, dtype=np.float64),
        base_phys_loss=np.asarray(loss_list, dtype=np.float64),
        nx_graph=nx_di,
    )
