import sys
from pathlib import Path

import numpy as np
import networkx as nx
import pytest

#1 Add src/ to path
SRC = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(SRC))

from network import (
    make_graph,
    graph_summary,
    compute_tau,
    simulate_network_sir,
    network_ensemble,
)


# ============================================================
# Graph generators
# ============================================================

class TestMakeGraph:

    def test_ER_correct_size(self):
        G = make_graph("ER", N=500, k_mean=6, seed=42)
        assert G.number_of_nodes() == 500

    def test_ER_mean_degree_close_to_target(self):
        G = make_graph("ER", N=1000, k_mean=6, seed=42)
        actual_k = np.mean([d for _, d in G.degree()])
        assert abs(actual_k - 6.0) < 1.0

    def test_WS_correct_size(self):
        G = make_graph("WS", N=500, k=6, p_rew=0.1, seed=42)
        assert G.number_of_nodes() == 500

    def test_WS_high_clustering(self):
        G = make_graph("WS", N=500, k=6, p_rew=0.05, seed=42)
        c = nx.average_clustering(G)
        assert c > 0.3, f"Expected high clustering, got {c:.3f}"

    def test_BA_correct_size(self):
        G = make_graph("BA", N=500, m=3, seed=42)
        assert G.number_of_nodes() == 500

    def test_BA_scale_free_hub_exists(self):
        G = make_graph("BA", N=1000, m=3, seed=42)
        degs = np.array([d for _, d in G.degree()])
        assert degs.max() > 3 * degs.mean(), \
            f"BA should create hubs: k_max={degs.max()}, k_mean={degs.mean():.1f}"

    def test_config_model_creates_graph(self):
        G = make_graph("config", N=500, power_law_exp=2.5, k_min=2, k_max=30, seed=42)
        assert G.number_of_nodes() == 500

    def test_unknown_kind_raises(self):
        with pytest.raises(ValueError):
            make_graph("UNKNOWN", N=100, seed=42)

    def test_reproducibility(self):
        G1 = make_graph("BA", N=500, m=3, seed=99)
        G2 = make_graph("BA", N=500, m=3, seed=99)
        assert G1.number_of_edges() == G2.number_of_edges()
        assert set(G1.edges()) == set(G2.edges())


class TestGraphSummary:

    def test_summary_has_all_keys(self):
        G = make_graph("ER", N=100, k_mean=4, seed=42)
        s = graph_summary(G)
        for k in ("N", "E", "k_mean", "k_max", "k_std",
                  "clustering", "components", "largest_cc"):
            assert k in s

    def test_summary_N_matches(self):
        G = make_graph("ER", N=100, k_mean=4, seed=42)
        s = graph_summary(G)
        assert s["N"] == 100


# ============================================================
# Parameter conversion
# ============================================================

class TestComputeTau:

    def test_tau_formula(self):
        #1 tau = R0 / (k_mean * infectious_period)
        tau = compute_tau(R0=2.5, k_mean=6.0, infectious_period=7.0)
        expected = 2.5 / (6.0 * 7.0)
        assert abs(tau - expected) < 1e-10

    def test_tau_scales_with_R0(self):
        tau1 = compute_tau(R0=1.0, k_mean=6.0, infectious_period=7.0)
        tau2 = compute_tau(R0=2.0, k_mean=6.0, infectious_period=7.0)
        assert abs(tau2 - 2 * tau1) < 1e-10


# ============================================================
# Network SIR simulation
# ============================================================

class TestNetworkSIR:

    def test_returns_arrays(self):
        G = make_graph("ER", N=200, k_mean=6, seed=42)
        t, S, I, R = simulate_network_sir(G, I0=5, R0=2.5, seed=42)
        assert len(t) == len(S) == len(I) == len(R)
        assert len(t) > 0

    def test_conservation_on_graph(self):
        N = 200
        G = make_graph("ER", N=N, k_mean=6, seed=42)
        t, S, I, R = simulate_network_sir(G, I0=5, R0=2.5, seed=42)
        totals = S + I + R
        assert (totals == N).all(), f"Sum not conserved: unique={np.unique(totals)}"

    def test_monotonic_R_on_graph(self):
        G = make_graph("ER", N=200, k_mean=6, seed=42)
        t, S, I, R = simulate_network_sir(G, I0=5, R0=2.5, seed=42)
        assert (np.diff(R) >= 0).all()

    def test_monotonic_S_on_graph(self):
        G = make_graph("ER", N=200, k_mean=6, seed=42)
        t, S, I, R = simulate_network_sir(G, I0=5, R0=2.5, seed=42)
        assert (np.diff(S) <= 0).all()


class TestNetworkEnsemble:

    def test_ensemble_shapes(self):
        n_runs = 3
        t_max = 60.0
        ens = network_ensemble(
            kind="ER", n_runs=n_runs, N=200, I0=5, R0=2.5,
            t_max=t_max, base_seed=0, k_mean=6
        )
        expected_cols = int(t_max) + 1
        assert ens['S_grid'].shape == (n_runs, expected_cols)
        assert ens['I_grid'].shape == (n_runs, expected_cols)
        assert ens['R_grid'].shape == (n_runs, expected_cols)

    def test_ensemble_conservation_on_grid(self):
        N = 200
        ens = network_ensemble(
            kind="ER", n_runs=3, N=N, I0=5, R0=2.5,
            t_max=60, base_seed=0, k_mean=6
        )
        totals = ens['S_grid'] + ens['I_grid'] + ens['R_grid']
        assert (totals == N).all()


# ============================================================
# Topology effect qualitative check
# ============================================================

class TestTopologyEffect:

    def test_WS_slower_than_ER(self):
        #1 High clustering in WS should slow epidemic vs random ER at same k_mean
        common = dict(n_runs=10, N=500, I0=5, R0=2.5,
                      infectious_period=7.0, t_max=180.0, base_seed=42)

        ens_ER = network_ensemble(kind="ER", k_mean=6, **common)
        ens_WS = network_ensemble(kind="WS", k=6, p_rew=0.05, **common)

        peak_ER = ens_ER['I_grid'].max(axis=1).mean()
        peak_WS = ens_WS['I_grid'].max(axis=1).mean()

        assert peak_WS < peak_ER, \
            f"Expected peak_WS < peak_ER, got WS={peak_WS:.1f}, ER={peak_ER:.1f}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
