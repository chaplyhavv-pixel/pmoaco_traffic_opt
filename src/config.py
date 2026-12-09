"""Модуль конфігурації параметрів симулятора, прогнозування, ACO та MCDM."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, Tuple

try:
    import yaml  # type: ignore
except ImportError:  # pragma: no cover
    yaml = None


def _parse_simple_yaml(text: str) -> Dict[str, Any]:
    """Мінімальний парсер config.yaml на випадок відсутності PyYAML."""
    root: Dict[str, Any] = {}
    section: Dict[str, Any] = root
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        key, _, val_str = line.strip().partition(":")
        key = key.strip()
        val_str = val_str.strip()
        if indent == 0 and not val_str:
            section = {}
            root[key] = section
            continue
        if val_str.lower() in ("true", "false"):
            val: Any = val_str.lower() == "true"
        elif val_str.lower() in ("null", "none", "~"):
            val = None
        else:
            try:
                val = ast.literal_eval(val_str)
            except Exception:
                val = val_str.strip('"\'')
        if indent == 0:
            root[key] = val
            section = root
        else:
            section[key] = val
    return root


@dataclass
class SimulationConfig:
    n_nodes: int = 30
    topology_type: str = "waxman"
    n_flows: int = 35
    n_epochs: int = 160
    warmup_epochs: int = 30
    epoch_sec: float = 1.0
    micro_ticks_per_epoch: int = 20
    buffer_sec: float = 0.08
    theta_max: float = 0.95
    base_seed: int = 42
    output_dir: str = "results"


@dataclass
class PredictionConfig:
    window_size: int = 25
    horizon: int = 3
    seasonal_period: int = 20
    horizon_discount: float = 0.75
    ewmv_alpha: float = 0.25
    reliability_kappa: float = 2.5
    risk_beta_realtime: float = 1.25
    risk_beta_bulk: float = 0.65


@dataclass
class ACOConfig:
    n_ants: int = 24
    n_iterations: int = 15
    candidate_k_paths: int = 6
    alpha: float = 1.0
    beta: float = 2.2
    rho_base: float = 0.15
    rho_min: float = 0.05
    rho_max: float = 0.65
    local_evap_xi: float = 0.10
    psi_evap: float = 0.55
    tau_min: float = 0.05
    tau_max: float = 5.0
    u_crit: float = 0.78
    pi_crit: float = 0.45
    gamma_crit: float = 0.55
    gamma_stab: float = 0.65
    entropy_threshold: float = 0.25
    pts_delta: float = 0.20
    archive_max_size: int = 25


@dataclass
class MCDMConfig:
    admin_weights: Tuple[float, float, float] = (0.40, 0.35, 0.25)
    sla_delay_ms: float = 85.0
    sla_loss: float = 0.02
    sla_mlu: float = 0.90
    aug_eps: float = 0.05
    hysteresis_delta: float = 0.035
    switch_penalty_lambda: float = 0.04


@dataclass
class ExperimentConfig:
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    prediction: PredictionConfig = field(default_factory=PredictionConfig)
    aco: ACOConfig = field(default_factory=ACOConfig)
    mcdm: MCDMConfig = field(default_factory=MCDMConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        """Завантаження конфігурації експерименту з YAML-файлу."""
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        raw: Dict[str, Any] = (
            yaml.safe_load(text) if yaml is not None else _parse_simple_yaml(text)
        ) or {}

        def _build(dc_cls: type, section: Dict[str, Any]) -> Any:
            valid = {f.name for f in fields(dc_cls)}
            filtered = {k: v for k, v in section.items() if k in valid}
            return dc_cls(**filtered)

        mcdm_raw = dict(raw.get("mcdm", {}))
        if "admin_weights" in mcdm_raw:
            mcdm_raw["admin_weights"] = tuple(mcdm_raw["admin_weights"])

        return cls(
            simulation=_build(SimulationConfig, raw.get("simulation", {})),
            prediction=_build(PredictionConfig, raw.get("prediction", {})),
            aco=_build(ACOConfig, raw.get("aco", {})),
            mcdm=_build(MCDMConfig, mcdm_raw),
        )
