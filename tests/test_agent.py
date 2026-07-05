import sys
from pathlib import Path

import numpy as np
import networkx as nx
import pytest

#1 Add src/ to path
SRC = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(SRC))

from agent import simulate_abm_seir, abm_ensemble


# ============================================================
# ABM basics
# ============================================================

class TestABMBasics:

    def test_returns_correct_keys(self):
        G = nx.erdos_renyi_graph(100, p=0.06, seed=42)
        res = simulate_abm_seir(G, R0=2.5, I0=5, days=60, seed=42)
        for k in ("t", "S", "E", "I", "R", "N", "tau", "gamma", "sigma"):
            assert k in res

    def test_conservation(self):
        G = nx.erdos_renyi_graph(200, p=0.06, seed=42)
        res = simulate_abm_seir(G, R0=2.5, I0=5, days=100, seed=42)
        totals = res["S"] + res["E"] + res["I"] + res["R"]
        assert (totals == 200).all(), f"unique={np.unique(totals)}"

    def test_R_monotone(self):
        G = nx.erdos_renyi_graph(200, p=0.06, seed=42)
        res = simulate_abm_seir(G, R0=2.5, I0=5, days=100, seed=42)
        assert (np.diff(res["R"]) >= 0).all()

    def test_S_monotone(self):
        G = nx.erdos_renyi_graph(200, p=0.06, seed=42)
        res = simulate_abm_seir(G, R0=2.5, I0=5, days=100, seed=42)
        assert (np.diff(res["S"]) <= 0).all()

    def test_reproducibility(self):
        G = nx.erdos_renyi_graph(100, p=0.06, seed=42)
        res1 = simulate_abm_seir(G, R0=2.5, I0=5, days=60, seed=99)
        res2 = simulate_abm_seir(G, R0=2.5, I0=5, days=60, seed=99)
        assert np.array_equal(res1["I"], res2["I"])
        assert np.array_equal(res1["R"], res2["R"])

    def test_higher_R0_higher_peak(self):
        G = nx.erdos_renyi_graph(500, p=0.024, seed=42)
        r1 = simulate_abm_seir(G, R0=1.2, I0=5, days=180, seed=42)
        r2 = simulate_abm_seir(G, R0=3.0, I0=5, days=180, seed=42)
        assert r2["I"].max() > r1["I"].max()


# ============================================================
# ABM ensemble
# ============================================================

class TestABMEnsemble:

    def test_ensemble_shapes(self):
        def gen(seed):
            return nx.erdos_renyi_graph(100, p=0.06, seed=seed)
        ens = abm_ensemble(gen, n_runs=3, R0=2.5, I0=5, days=60, base_seed=0)
        assert ens["S_grid"].shape[0] == 3
        assert len(ens["trajectories"]) == 3

    def test_ensemble_conservation(self):
        def gen(seed):
            return nx.erdos_renyi_graph(100, p=0.06, seed=seed)
        ens = abm_ensemble(gen, n_runs=3, R0=2.5, I0=5, days=60, base_seed=0)
        totals = ens["S_grid"] + ens["E_grid"] + ens["I_grid"] + ens["R_grid"]
        assert (totals == 100).all()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
