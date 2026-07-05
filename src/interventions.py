import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
from scipy.integrate import odeint
from pathlib import Path


# ============================================================
# Intervention configuration
# ============================================================

@dataclass
class Intervention:
    isolation_start: float | None = None
    isolation_strength: float = 0.0
    distancing_start: float | None = None
    distancing_strength: float = 0.0
    vaccination_start: float | None = None
    vax_rate: float = 0.0
    name: str = "no intervention"


def _step(x, threshold):
    #1 Smooth step function (sigmoid over ~2 days for solver stability)
    if threshold is None:
        return 0.0
    return 1.0 / (1.0 + np.exp(-(x - threshold) / 0.5))


# ============================================================
# SEIR with time-dependent NPIs
# ============================================================

def _seir_with_npi(y, t, beta0, sigma, gamma, N, npi):
    S, E, I, R = y

    #1 Reduce beta by distancing and isolation
    beta_eff = beta0
    if npi.distancing_start is not None:
        beta_eff *= (1.0 - npi.distancing_strength * _step(t, npi.distancing_start))
    if npi.isolation_start is not None:
        beta_eff *= (1.0 - npi.isolation_strength * _step(t, npi.isolation_start))

    #2 Vaccination flow from S to R (cap at available S)
    vax_flow = 0.0
    if npi.vaccination_start is not None and npi.vax_rate > 0:
        vax_flow = npi.vax_rate * _step(t, npi.vaccination_start) * S
        vax_flow = min(vax_flow, S)

    #3 SEIR ODEs with intervention terms
    dS = -beta_eff * S * I / N - vax_flow
    dE = beta_eff * S * I / N - sigma * E
    dI = sigma * E - gamma * I
    dR = gamma * I + vax_flow
    return dS, dE, dI, dR


def simulate_seir_with_intervention(N=10_000, I0=10, R0=2.5,
                                     incubation_period=5.0,
                                     infectious_period=7.0,
                                     days=180, npi=None):
    if npi is None:
        npi = Intervention()

    #1 Convert R0 to rate constants
    gamma = 1.0 / infectious_period
    sigma = 1.0 / incubation_period
    beta = R0 * gamma

    #2 Initial conditions
    S0 = N - I0
    y0 = (S0, 0.0, I0, 0.0)
    t = np.linspace(0, days, days + 1)

    #3 Integrate with NPI-modified equations
    result = odeint(_seir_with_npi, y0, t,
                    args=(beta, sigma, gamma, N, npi),
                    rtol=1e-6, atol=1e-6)
    S, E, I, R = result.T
    return t, S, E, I, R


# ============================================================
# Scenario comparison
# ============================================================

def compare_scenarios(scenarios, N, I0, R0, days=180,
                       incubation_period=5.0, infectious_period=7.0):
    results = []
    for npi in scenarios:
        t, S, E, I, R = simulate_seir_with_intervention(
            N=N, I0=I0, R0=R0, days=days,
            incubation_period=incubation_period,
            infectious_period=infectious_period,
            npi=npi,
        )
        results.append((npi, t, S, E, I, R))
    return results


def summarize_scenario(npi, t, S, E, I, R, N):
    peak_I = float(I.max())
    peak_day = float(t[I.argmax()])
    attack_rate = float(R[-1] / N)
    return {
        "name": npi.name,
        "peak_I": peak_I,
        "peak_day": peak_day,
        "attack_rate": attack_rate,
        "peak_pct": 100 * peak_I / N,
    }


# ============================================================
# Plotting
# ============================================================

SCENARIO_COLORS = ["tab:red", "tab:orange", "tab:blue", "tab:green", "tab:purple"]


def plot_scenarios(results, N,
                   title="NPI intervention scenarios comparison",
                   save_path=None):
    fig, ax = plt.subplots(figsize=(12, 6))

    #1 Plot I(t) for each scenario, mark intervention start days
    for i, (npi, t, S, E, I, R) in enumerate(results):
        color = SCENARIO_COLORS[i % len(SCENARIO_COLORS)]
        peak = I.max()
        ax.plot(t, I, color=color, linewidth=2,
                label=f"{npi.name} (peak {peak:.0f})")

        markers = []
        if npi.isolation_start is not None:
            markers.append(("iso", npi.isolation_start))
        if npi.distancing_start is not None:
            markers.append(("dist", npi.distancing_start))
        if npi.vaccination_start is not None:
            markers.append(("vax", npi.vaccination_start))
        for label, day in markers:
            ax.axvline(day, color=color, linestyle=":", alpha=0.4, linewidth=1)

    ax.set_xlabel("Days from epidemic start")
    ax.set_ylabel("Infected count I(t)")
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=120)
        print(f"Saved figure: {save_path}")
    plt.show()


def plot_scenarios_bar_summary(summaries, N, save_path=None):
    names = [s["name"] for s in summaries]
    peaks = [s["peak_pct"] for s in summaries]
    attacks = [100 * s["attack_rate"] for s in summaries]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    colors = SCENARIO_COLORS[:len(names)]

    #1 Peak bar chart
    ax1.barh(names, peaks, color=colors)
    ax1.set_xlabel("Peak infected I(t) [% of population]")
    ax1.set_title("Epidemic peak by scenario")
    ax1.grid(True, axis="x", alpha=0.3)
    for i, v in enumerate(peaks):
        ax1.text(v + 0.3, i, f"{v:.1f}%", va="center", fontsize=9)

    #2 Attack rate bar chart
    ax2.barh(names, attacks, color=colors)
    ax2.set_xlabel("Attack rate = R(T)/N [%]")
    ax2.set_title("Total infected fraction")
    ax2.grid(True, axis="x", alpha=0.3)
    for i, v in enumerate(attacks):
        ax2.text(v + 0.5, i, f"{v:.1f}%", va="center", fontsize=9)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120)
        print(f"Saved figure: {save_path}")
    plt.show()


# ============================================================
# Demo runner
# ============================================================

if __name__ == "__main__":
    results_dir = Path(__file__).parent.parent / "results"
    results_dir.mkdir(exist_ok=True)

    N = 100_000
    I0 = 100
    R0 = 2.5
    days = 240

    #1 Define five comparison scenarios
    scenarios = [
        Intervention(name="baseline (no NPI)"),
        Intervention(
            name="isolation 60% (from day 30)",
            isolation_start=30, isolation_strength=0.6,
        ),
        Intervention(
            name="distancing 40% (from day 30)",
            distancing_start=30, distancing_strength=0.4,
        ),
        Intervention(
            name="vaccination 1%/day (from day 30)",
            vaccination_start=30, vax_rate=0.01,
        ),
        Intervention(
            name="combined: iso 50% + dist 30% + vax 0.5%/d",
            isolation_start=30, isolation_strength=0.5,
            distancing_start=30, distancing_strength=0.3,
            vaccination_start=30, vax_rate=0.005,
        ),
    ]

    results = compare_scenarios(scenarios, N=N, I0=I0, R0=R0, days=days)

    #2 Summarize each scenario
    summaries = []
    for npi, t, S, E, I, R in results:
        s = summarize_scenario(npi, t, S, E, I, R, N)
        summaries.append(s)
        print(f"{s['name']}: peak={s['peak_I']:.0f} ({s['peak_pct']:.2f}%) "
              f"on day {s['peak_day']:.0f}, attack={100*s['attack_rate']:.2f}%")

    #3 Plot I(t) curves for all scenarios
    plot_scenarios(
        results, N=N,
        title=f"NPI impact on SEIR dynamics (N={N}, R0={R0})",
        save_path=str(results_dir / "interventions_curves.png"),
    )

    #4 Plot summary bars (peak vs attack rate)
    plot_scenarios_bar_summary(
        summaries, N=N,
        save_path=str(results_dir / "interventions_summary_bars.png"),
    )

    #5 Report peak reduction versus baseline
    base_peak = summaries[0]["peak_I"]
    for s in summaries[1:]:
        red = 100 * (1 - s["peak_I"] / base_peak)
        print(f"peak reduction {s['name']}: -{red:.1f}%")
