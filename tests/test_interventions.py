import sys
from pathlib import Path

import numpy as np
import pytest

#1 Add src/ to path
SRC = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(SRC))

from interventions import (
    Intervention,
    simulate_seir_with_intervention,
    compare_scenarios,
    summarize_scenario,
)


# ============================================================
# Baseline model behavior
# ============================================================

class TestBaseline:

    def test_no_intervention_matches_seir_qualitatively(self):
        t, S, E, I, R = simulate_seir_with_intervention(
            N=10_000, I0=10, R0=2.5, days=180,
            npi=Intervention(),
        )
        assert 800 < I.max() < 2500
        assert R[-1] / 10_000 > 0.8

    def test_conservation_no_vaccination(self):
        N = 10_000
        t, S, E, I, R = simulate_seir_with_intervention(
            N=N, I0=10, R0=2.5, days=180, npi=Intervention(),
        )
        totals = S + E + I + R
        assert np.allclose(totals, N, rtol=1e-4)

    def test_conservation_with_vaccination(self):
        N = 10_000
        npi = Intervention(vaccination_start=20, vax_rate=0.005)
        t, S, E, I, R = simulate_seir_with_intervention(
            N=N, I0=10, R0=2.5, days=180, npi=npi,
        )
        totals = S + E + I + R
        assert np.allclose(totals, N, rtol=1e-4)


# ============================================================
# Effect of interventions on peak
# ============================================================

class TestInterventionEffects:

    def _peak(self, npi):
        _, _, _, I, _ = simulate_seir_with_intervention(
            N=100_000, I0=100, R0=2.5, days=240, npi=npi,
        )
        return I.max()

    def test_isolation_reduces_peak(self):
        base = self._peak(Intervention())
        with_iso = self._peak(Intervention(
            isolation_start=30, isolation_strength=0.6))
        assert with_iso < base * 0.5, \
            f"Isolation 60% should reduce peak by >50%. base={base:.0f}, iso={with_iso:.0f}"

    def test_distancing_reduces_peak(self):
        base = self._peak(Intervention())
        with_dist = self._peak(Intervention(
            distancing_start=30, distancing_strength=0.4))
        assert with_dist < base

    def test_vaccination_reduces_peak(self):
        base = self._peak(Intervention())
        with_vax = self._peak(Intervention(
            vaccination_start=30, vax_rate=0.01))
        assert with_vax < base

    def test_stronger_intervention_stronger_effect(self):
        p_weak = self._peak(Intervention(
            isolation_start=30, isolation_strength=0.3))
        p_strong = self._peak(Intervention(
            isolation_start=30, isolation_strength=0.7))
        assert p_strong < p_weak

    def test_earlier_intervention_stronger_effect(self):
        p_late = self._peak(Intervention(
            isolation_start=60, isolation_strength=0.5))
        p_early = self._peak(Intervention(
            isolation_start=20, isolation_strength=0.5))
        assert p_early < p_late


# ============================================================
# Summary helper
# ============================================================

class TestSummarize:

    def test_summary_has_all_keys(self):
        t, S, E, I, R = simulate_seir_with_intervention(
            N=10_000, I0=10, R0=2.5, days=180, npi=Intervention(),
        )
        s = summarize_scenario(Intervention(name="test"), t, S, E, I, R, N=10_000)
        for k in ("name", "peak_I", "peak_day", "attack_rate", "peak_pct"):
            assert k in s

    def test_peak_pct_is_percentage(self):
        t, S, E, I, R = simulate_seir_with_intervention(
            N=10_000, I0=10, R0=2.5, days=180, npi=Intervention(),
        )
        s = summarize_scenario(Intervention(), t, S, E, I, R, N=10_000)
        assert 0 <= s["peak_pct"] <= 100


# ============================================================
# Compare scenarios
# ============================================================

class TestCompareScenarios:

    def test_returns_correct_count(self):
        scenarios = [Intervention(), Intervention(isolation_start=30,
                                                    isolation_strength=0.5)]
        results = compare_scenarios(scenarios, N=10_000, I0=10, R0=2.5, days=100)
        assert len(results) == 2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
