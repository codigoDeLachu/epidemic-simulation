import sys
from pathlib import Path

import numpy as np
import pytest

#1 Add src/ to path so tests run without package install
SRC = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(SRC))

from compartmental import (
    simulate_sir,
    simulate_seir,
    gillespie_sir,
    gillespie_ensemble,
)


# ============================================================
# Deterministic SIR (ODE via LSODA)
# ============================================================

class TestDeterministicSIR:

    def test_conservation_of_population(self):
        N = 10_000
        t, S, I, R = simulate_sir(N=N, I0=10, R0=2.5, infectious_period=7)
        totals = S + I + R
        assert np.allclose(totals, N, rtol=1e-6), \
            f"Population not conserved: min={totals.min()}, max={totals.max()}"

    def test_non_negative(self):
        t, S, I, R = simulate_sir(N=10_000, I0=10, R0=2.5, infectious_period=7)
        assert (S >= -1e-6).all()
        assert (I >= -1e-6).all()
        assert (R >= -1e-6).all()

    def test_no_epidemic_when_R0_below_1(self):
        t, S, I, R = simulate_sir(N=10_000, I0=100, R0=0.8, infectious_period=7,
                                   days=300)
        assert I[-1] < I[0], "With R0<1 epidemic must die out"
        assert I[-1] < 1, f"After long time I should be ~0, got {I[-1]:.2f}"

    def test_higher_R0_higher_peak(self):
        _, _, I1, _ = simulate_sir(N=10_000, I0=10, R0=1.5, infectious_period=7)
        _, _, I2, _ = simulate_sir(N=10_000, I0=10, R0=2.5, infectious_period=7)
        _, _, I3, _ = simulate_sir(N=10_000, I0=10, R0=3.5, infectious_period=7)
        assert I1.max() < I2.max() < I3.max()

    def test_final_size_relation(self):
        #1 Analytic solution for R0=2.5 gives attack rate ~0.893
        N = 10_000
        t, S, I, R = simulate_sir(N=N, I0=10, R0=2.5, infectious_period=7, days=500)
        attack_rate = R[-1] / N
        assert 0.85 < attack_rate < 0.92, \
            f"Expected attack rate ~0.89 for R0=2.5, got {attack_rate:.3f}"


# ============================================================
# SEIR
# ============================================================

class TestSEIR:

    def test_conservation(self):
        N = 10_000
        t, S, E, I, R = simulate_seir(N=N, I0=10, R0=2.5,
                                       incubation_period=5, infectious_period=7)
        totals = S + E + I + R
        assert np.allclose(totals, N, rtol=1e-6)

    def test_E_peaks_before_I(self):
        t, S, E, I, R = simulate_seir(N=10_000, I0=10, R0=2.5,
                                       incubation_period=5, infectious_period=7)
        t_peak_E = t[E.argmax()]
        t_peak_I = t[I.argmax()]
        assert t_peak_E < t_peak_I, \
            f"E peak ({t_peak_E:.1f}) should precede I peak ({t_peak_I:.1f})"


# ============================================================
# Stochastic Gillespie SSA
# ============================================================

class TestGillespieSIR:

    def test_conservation_stochastic(self):
        t_e, S, I, R = gillespie_sir(N=1000, I0=10, R0=2.5, seed=42)
        totals = S + I + R
        assert (totals == 1000).all(), \
            f"Population not conserved: unique={np.unique(totals)}"

    def test_monotonic_time(self):
        t_e, S, I, R = gillespie_sir(N=1000, I0=10, R0=2.5, seed=42)
        assert (np.diff(t_e) >= 0).all()

    def test_monotonic_R(self):
        t_e, S, I, R = gillespie_sir(N=1000, I0=10, R0=2.5, seed=42)
        assert (np.diff(R) >= 0).all()

    def test_monotonic_S(self):
        t_e, S, I, R = gillespie_sir(N=1000, I0=10, R0=2.5, seed=42)
        assert (np.diff(S) <= 0).all()

    def test_reproducibility(self):
        t1, S1, I1, R1 = gillespie_sir(N=1000, I0=10, R0=2.5, seed=123)
        t2, S2, I2, R2 = gillespie_sir(N=1000, I0=10, R0=2.5, seed=123)
        assert np.array_equal(t1, t2)
        assert np.array_equal(S1, S2)
        assert np.array_equal(I1, I2)
        assert np.array_equal(R1, R2)

    def test_different_seeds_diverge(self):
        _, _, I1, _ = gillespie_sir(N=1000, I0=10, R0=2.5, seed=1)
        _, _, I2, _ = gillespie_sir(N=1000, I0=10, R0=2.5, seed=2)
        assert len(I1) != len(I2) or not np.array_equal(I1, I2)


# ============================================================
# Kurtz convergence check
# ============================================================

class TestKurtzConvergence:

    def test_ssa_mean_converges_to_ode_large_N(self):
        #1 For N=10000, SSA mean peak should be within 15% of ODE peak
        N = 10_000
        R0_val = 2.5

        ens = gillespie_ensemble(
            n_runs=20, N=N, I0=100, R0=R0_val,
            infectious_period=7, t_max=180.0, base_seed=999
        )
        t_det, S_det, I_det, R_det = simulate_sir(
            N=N, I0=100, R0=R0_val, infectious_period=7, days=180
        )

        peak_ssa = ens['I_grid'].max(axis=1).mean()
        peak_ode = I_det.max()
        rel_diff = abs(peak_ssa - peak_ode) / peak_ode
        assert rel_diff < 0.15, \
            f"SSA peak={peak_ssa:.0f} too far from ODE={peak_ode:.0f} " \
            f"({100*rel_diff:.1f}%)"


# ============================================================
# Ensemble
# ============================================================

class TestGillespieEnsemble:

    def test_ensemble_shapes(self):
        n_runs = 5
        t_max = 100.0
        ens = gillespie_ensemble(n_runs=n_runs, N=500, I0=5, R0=2.0,
                                  t_max=t_max, base_seed=0)
        expected_cols = int(t_max) + 1
        assert ens['S_grid'].shape == (n_runs, expected_cols)
        assert ens['I_grid'].shape == (n_runs, expected_cols)
        assert ens['R_grid'].shape == (n_runs, expected_cols)
        assert len(ens['trajectories']) == n_runs

    def test_ensemble_conservation(self):
        N = 500
        ens = gillespie_ensemble(n_runs=5, N=N, I0=5, R0=2.0, base_seed=0)
        totals = ens['S_grid'] + ens['I_grid'] + ens['R_grid']
        assert (totals == N).all()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
