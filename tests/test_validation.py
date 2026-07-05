import sys
from pathlib import Path

import numpy as np
import pytest

#1 Add src/ to path
SRC = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(SRC))

from validation import (
    load_owid_wave,
    simulate_seir_with_incidence,
    fit_seir_to_data,
    compute_metrics,
)


# ============================================================
# Metrics
# ============================================================

class TestMetrics:

    def test_perfect_fit_r2_equals_1(self):
        obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        pred = obs.copy()
        m = compute_metrics(obs, pred)
        assert abs(m["r2"] - 1.0) < 1e-10
        assert m["rmse"] < 1e-10

    def test_constant_prediction_r2_zero(self):
        obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        pred = np.full_like(obs, obs.mean())
        m = compute_metrics(obs, pred)
        assert abs(m["r2"]) < 1e-10

    def test_terrible_prediction_negative_r2(self):
        obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        pred = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
        m = compute_metrics(obs, pred)
        assert m["r2"] < 0

    def test_nrmse_scale_invariance(self):
        obs = np.array([100.0, 200.0, 300.0])
        pred = np.array([110.0, 210.0, 310.0])
        m1 = compute_metrics(obs, pred)
        m2 = compute_metrics(10 * obs, 10 * pred)
        assert abs(m1["nrmse"] - m2["nrmse"]) < 1e-10


# ============================================================
# SEIR simulation with incidence output
# ============================================================

class TestSEIRIncidence:

    def test_incidence_shape(self):
        t, S, E, I, R, inc = simulate_seir_with_incidence(
            R0=2.5, N=10_000, I0=10, days=100
        )
        assert len(t) == len(inc) == 101
        assert (inc >= 0).all()

    def test_conservation(self):
        t, S, E, I, R, inc = simulate_seir_with_incidence(
            R0=2.5, N=10_000, I0=10, days=100
        )
        totals = S + E + I + R
        assert np.allclose(totals, 10_000, rtol=1e-6)


# ============================================================
# Sanity checks on synthetic data
# ============================================================

class TestFitSanity:

    def test_fit_recovers_R0_on_synthetic_data(self):
        #1 If we generate data from the model, the fit should recover its R0
        N = 100_000
        R0_true = 2.3
        I0_true = 200
        k_report_true = 0.5

        t, S, E, I, R, incidence = simulate_seir_with_incidence(
            R0=R0_true, N=N, I0=I0_true, days=120
        )
        synthetic_obs = k_report_true * incidence

        fit = fit_seir_to_data(
            synthetic_obs, N=N,
            incubation_period=5.0, infectious_period=7.0,
            R0_init=1.5, I0_init=100.0, k_report_init=0.3,
        )
        rel_err = abs(fit["R0"] - R0_true) / R0_true
        assert rel_err < 0.15, \
            f"R0={R0_true} not recovered: fit={fit['R0']:.3f} (err {100*rel_err:.1f}%)"
        assert fit["r2"] > 0.95, \
            f"R^2 on synthetic data should be >0.95, got {fit['r2']:.3f}"

    def test_fit_returns_valid_k_report(self):
        N = 100_000
        t, S, E, I, R, incidence = simulate_seir_with_incidence(
            R0=2.0, N=N, I0=100, days=100
        )
        obs = 0.3 * incidence
        fit = fit_seir_to_data(obs, N=N)
        assert 0.0 < fit["k_report"] < 1.0


# ============================================================
# OWID loading (skipped if data file missing)
# ============================================================

OWID_PATH = Path(__file__).parent.parent / "data" / "raw" / "owid-covid-data.csv"


@pytest.mark.skipif(not OWID_PATH.exists(), reason="OWID data file not found")
class TestOWIDLoading:

    def test_load_poland_fall_2020(self):
        df = load_owid_wave(
            country="Poland",
            start_date="2020-09-01",
            end_date="2021-01-31",
        )
        assert len(df) > 100
        assert "date" in df.columns
        assert "new_cases_smoothed" in df.columns
        assert df.new_cases_smoothed.max() > 10_000

    def test_population_column(self):
        df = load_owid_wave("Poland", "2020-09-01", "2021-01-31")
        assert df.population.iloc[0] > 30_000_000


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
