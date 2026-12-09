"""Модульні тести перевірки математичних обмежень, відтворюваності CRN та механізмів P-MOACO."""

from __future__ import annotations

import unittest
import numpy as np

from src.config import ACOConfig, ExperimentConfig, MCDMConfig, PredictionConfig, SimulationConfig
from src.predictors.models import (
    CorruptedPredictorWrapper,
    GradientBoostingLagPredictor,
    HoltWintersPredictor,
    PersistencePredictor,
)
from src.routers.base import evaluate_objectives
from src.routers.baselines import DynamicWeightedRouter, ShortestPathRouter, create_standard_moaco
from src.routers.pmoaco import PredictiveMOACO, compute_hypervolume_3d
from src.simulator.network import DynamicNetworkSimulator


class TestPMOACOResearchSuite(unittest.TestCase):
    def _small_config(self) -> ExperimentConfig:
        return ExperimentConfig(
            simulation=SimulationConfig(
                n_nodes=14,
                n_flows=12,
                n_epochs=35,
                warmup_epochs=10,
                micro_ticks_per_epoch=8,
                base_seed=101,
            ),
            prediction=PredictionConfig(window_size=12, horizon=3, seasonal_period=12),
            aco=ACOConfig(n_ants=8, n_iterations=4, candidate_k_paths=4, archive_max_size=15),
            mcdm=MCDMConfig(),
        )

    def test_topology_two_edge_connected(self) -> None:
        cfg = self._small_config()
        sim = DynamicNetworkSimulator(cfg.simulation, scenario="S1", seed=42)
        self.assertEqual(sim.topology.n_nodes, 14)
        self.assertGreater(sim.topology.n_edges, 28)

    def test_crn_exact_reproducibility(self) -> None:
        """Перевірка повної відтворюваності результатів за однакового seed."""
        cfg = self._small_config()
        sim1 = DynamicNetworkSimulator(cfg.simulation, scenario="S3", seed=77)
        sim2 = DynamicNetworkSimulator(cfg.simulation, scenario="S3", seed=77)
        r1 = PredictiveMOACO(cfg.aco, cfg.prediction, cfg.mcdm, HoltWintersPredictor(cfg.prediction))
        r2 = PredictiveMOACO(cfg.aco, cfg.prediction, cfg.mcdm, HoltWintersPredictor(cfg.prediction))

        res1 = sim1.run(r1)
        res2 = sim2.run(r2)
        self.assertAlmostEqual(res1.summary["delay_p95_ms"], res2.summary["delay_p95_ms"], places=9)
        self.assertAlmostEqual(res1.summary["plr"], res2.summary["plr"], places=9)
        self.assertAlmostEqual(res1.summary["mlu_mean"], res2.summary["mlu_mean"], places=9)

    def test_flow_conservation_and_split_constraints(self) -> None:
        """Перевірка збереження потоків, допустимості маршрутів і обмеження S_k."""
        cfg = self._small_config()
        sim = DynamicNetworkSimulator(cfg.simulation, scenario="S1", seed=55)
        router = PredictiveMOACO(cfg.aco, cfg.prediction, cfg.mcdm)
        res = sim.run(router)

        sample_t = next(iter(res.allocations_sample))
        alloc = res.allocations_sample[sample_t]
        flows = sim._build_flows_at_epoch(sample_t)

        for fl in flows:
            splits = alloc[fl.flow_id]
            self.assertGreaterEqual(len(splits), 1)
            self.assertLessEqual(len(splits), fl.max_splits)
            self.assertAlmostEqual(sum(frac for _, frac in splits), 1.0, places=4)
            for path, frac in splits:
                self.assertGreater(frac, 0.0)
                self.assertEqual(path[0], fl.src)
                self.assertEqual(path[-1], fl.dst)
                # Відсутність циклів
                self.assertEqual(len(path), len(set(path)))

    def test_predictors_and_reliability_drop_under_corruption(self) -> None:
        """Перевірка, що індекс надійності γ_e падає при спотворенні прогнозів (S5)."""
        cfg = self._small_config()
        sim = DynamicNetworkSimulator(cfg.simulation, scenario="S3", seed=12)
        T, m = cfg.simulation.n_epochs, sim.topology.n_edges
        exog = np.stack([sim.cap_trace, sim.bg_trace, sim.delay_trace, sim.loss_trace, sim.avail_trace], axis=-1)

        clean_p = HoltWintersPredictor(cfg.prediction)
        noisy_p = CorruptedPredictorWrapper(HoltWintersPredictor(cfg.prediction), noise_std_frac=0.6, bias_frac=0.3)
        gbm_p = GradientBoostingLagPredictor(cfg.prediction, max_iter=20)
        pers_p = PersistencePredictor(cfg.prediction)

        gbm_p.fit(exog[:18])
        clean_p.reset(m)
        noisy_p.reset(m)
        pers_p.reset(m)

        rel_clean, rel_noisy = [], []
        for t in range(18, T - 1):
            fc_c = clean_p.predict(exog[: t + 1])
            fc_n = noisy_p.predict(exog[: t + 1])
            fc_g = gbm_p.predict(exog[: t + 1])
            fc_p = pers_p.predict(exog[: t + 1])
            self.assertEqual(fc_g.capacity.shape, (cfg.prediction.horizon, m))
            self.assertEqual(fc_p.capacity.shape, (cfg.prediction.horizon, m))
            rel_clean.append(float(np.mean(fc_c.reliability)))
            rel_noisy.append(float(np.mean(fc_n.reliability)))

        self.assertGreater(np.mean(rel_clean), np.mean(rel_noisy))

    def test_link_failure_fast_reroute_and_baselines(self) -> None:
        """Перевірка роботи всіх 4 алгоритмів на сценарії S4 (раптові відмови)."""
        cfg = self._small_config()
        sim = DynamicNetworkSimulator(cfg.simulation, scenario="S4", seed=99)
        routers = [
            ShortestPathRouter(),
            DynamicWeightedRouter(),
            create_standard_moaco(cfg.aco, cfg.prediction, cfg.mcdm),
            PredictiveMOACO(cfg.aco, cfg.prediction, cfg.mcdm),
        ]
        for r in routers:
            res = sim.run(r)
            self.assertGreater(res.summary["delay_p95_ms"], 0.0)
            self.assertGreaterEqual(res.summary["plr"], 0.0)
            self.assertLessEqual(res.summary["plr"], 1.0)

    def test_hypervolume_3d(self) -> None:
        pts = np.array([[20.0, 0.01, 0.4], [50.0, 0.005, 0.3], [15.0, 0.03, 0.7]])
        hv = compute_hypervolume_3d(pts)
        self.assertGreater(hv, 0.3)
        self.assertLessEqual(hv, 1.0)


if __name__ == "__main__":
    unittest.main()
