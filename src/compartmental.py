import numpy as np
from scipy.integrate import odeint
import matplotlib.pyplot as plt
from pathlib import Path


# ============================================================
# SIR model (deterministic, ODE)
# ============================================================

def sir_equations(y, t, beta, gamma, N):
    S, I, R = y
    dS = -beta * S * I / N
    dI = beta * S * I / N - gamma * I
    dR = gamma * I
    return dS, dI, dR


def simulate_sir(N=10_000, I0=10, R0=2.5, infectious_period=7, days=180):
    #1 Convert epidemic parameters to rate constants
    gamma = 1.0 / infectious_period
    beta = R0 * gamma

    #2 Set initial conditions
    S0 = N - I0
    y0 = (S0, I0, 0)

    #3 Integrate ODE with LSODA (scipy.integrate.odeint)
    t = np.linspace(0, days, days + 1)
    result = odeint(sir_equations, y0, t, args=(beta, gamma, N))
    S, I, R = result.T
    return t, S, I, R


# ============================================================
# SEIR model (with incubation period)
# ============================================================

def seir_equations(y, t, beta, sigma, gamma, N):
    S, E, I, R = y
    dS = -beta * S * I / N
    dE = beta * S * I / N - sigma * E
    dI = sigma * E - gamma * I
    dR = gamma * I
    return dS, dE, dI, dR


def simulate_seir(N=10_000, E0=0, I0=10, R0=2.5,
                  incubation_period=5, infectious_period=7, days=180):
    #1 Convert epidemic parameters to rate constants
    gamma = 1.0 / infectious_period
    sigma = 1.0 / incubation_period
    beta = R0 * gamma

    #2 Set initial conditions
    S0 = N - E0 - I0
    y0 = (S0, E0, I0, 0)

    #3 Integrate ODE with LSODA
    t = np.linspace(0, days, days + 1)
    result = odeint(seir_equations, y0, t, args=(beta, sigma, gamma, N))
    S, E, I, R = result.T
    return t, S, E, I, R


# ============================================================
# SIR stochastic variant (Gillespie SSA)
# Algorithm 2 from section 2.3 of the report
# ============================================================

def gillespie_sir(N=10_000, I0=10, R0=2.5, infectious_period=7,
                  t_max=180.0, seed=None):
    #1 Convert R0 to rate constants
    rng = np.random.default_rng(seed)
    gamma = 1.0 / infectious_period
    beta = R0 * gamma

    #2 Initialize state and event log
    t = 0.0
    S = N - I0
    I = I0
    R = 0
    t_events = [t]
    S_arr = [S]
    I_arr = [I]
    R_arr = [R]

    #3 Main event loop
    while t < t_max and I > 0:
        a_inf = beta * S * I / N
        a_rec = gamma * I
        a_0 = a_inf + a_rec
        if a_0 <= 0:
            break

        #4 Sample next event time (exponential distribution)
        u1, u2 = rng.random(), rng.random()
        dt = -np.log(u1) / a_0
        t += dt

        #5 Sample event type weighted by rates
        if u2 * a_0 < a_inf:
            S -= 1
            I += 1
        else:
            I -= 1
            R += 1

        t_events.append(t)
        S_arr.append(S)
        I_arr.append(I)
        R_arr.append(R)

    return np.array(t_events), np.array(S_arr), np.array(I_arr), np.array(R_arr)


def gillespie_ensemble(n_runs=100, N=10_000, I0=10, R0=2.5,
                       infectious_period=7, t_max=180.0, base_seed=0):
    #1 Prepare storage for per-run trajectories and interpolation grid
    trajectories = []
    extinction_count = 0
    t_grid = np.arange(0, t_max + 1.0, 1.0)
    S_grid = np.zeros((n_runs, len(t_grid)))
    I_grid = np.zeros((n_runs, len(t_grid)))
    R_grid = np.zeros((n_runs, len(t_grid)))

    #2 Run n_runs independent simulations
    for i in range(n_runs):
        t_e, S_e, I_e, R_e = gillespie_sir(
            N=N, I0=I0, R0=R0,
            infectious_period=infectious_period,
            t_max=t_max, seed=base_seed + i
        )
        trajectories.append((t_e, S_e, I_e, R_e))

        #3 Step-wise interpolation onto uniform daily grid
        idx = np.searchsorted(t_e, t_grid, side='right') - 1
        idx = np.clip(idx, 0, len(t_e) - 1)
        S_grid[i] = S_e[idx]
        I_grid[i] = I_e[idx]
        R_grid[i] = R_e[idx]

        #4 Count extinction cases (epidemic did not develop)
        if I_e[-1] == 0 and R_e[-1] < 0.1 * N:
            extinction_count += 1

    return {
        'trajectories': trajectories,
        't_grid': t_grid,
        'S_grid': S_grid,
        'I_grid': I_grid,
        'R_grid': R_grid,
        'extinction_count': extinction_count,
    }


# ============================================================
# Plotting
# ============================================================

def plot_sir(t, S, I, R, title="SIR model", save_path=None):
    plt.figure(figsize=(10, 6))
    plt.plot(t, S, label="Susceptible (S)", color="tab:blue", linewidth=2)
    plt.plot(t, I, label="Infected (I)", color="tab:red", linewidth=2)
    plt.plot(t, R, label="Recovered (R)", color="tab:green", linewidth=2)
    plt.xlabel("Days")
    plt.ylabel("Number of individuals")
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120)
        print(f"Saved figure: {save_path}")
    plt.show()


def plot_seir(t, S, E, I, R, title="SEIR model", save_path=None):
    plt.figure(figsize=(10, 6))
    plt.plot(t, S, label="Susceptible (S)", color="tab:blue", linewidth=2)
    plt.plot(t, E, label="Exposed (E)", color="tab:orange", linewidth=2)
    plt.plot(t, I, label="Infected (I)", color="tab:red", linewidth=2)
    plt.plot(t, R, label="Recovered (R)", color="tab:green", linewidth=2)
    plt.xlabel("Days")
    plt.ylabel("Number of individuals")
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120)
        print(f"Saved figure: {save_path}")
    plt.show()


def plot_gillespie_vs_ode(ensemble, t_ode, I_ode, N,
                          title="SIR: deterministic vs. stochastic",
                          save_path=None):
    #1 Extract stochastic percentiles
    t_grid = ensemble['t_grid']
    I_grid = ensemble['I_grid']
    p5 = np.percentile(I_grid, 5, axis=0)
    p50 = np.percentile(I_grid, 50, axis=0)
    p95 = np.percentile(I_grid, 95, axis=0)

    plt.figure(figsize=(11, 6))

    #2 Plot individual stochastic trajectories (semi-transparent)
    for t_e, S_e, I_e, R_e in ensemble['trajectories']:
        plt.plot(t_e, I_e, color="tab:red", alpha=0.08, linewidth=0.8)

    #3 Plot 5-95 percentile band and median
    plt.fill_between(t_grid, p5, p95, color="tab:red", alpha=0.25,
                     label="stochastic (5-95 percentile)")
    plt.plot(t_grid, p50, color="tab:red", linewidth=2, linestyle="--",
             label="stochastic (median)")

    #4 Overlay deterministic ODE solution
    plt.plot(t_ode, I_ode, color="black", linewidth=2.2,
             label="deterministic (ODE)")

    n_ext = ensemble['extinction_count']
    n_total = len(ensemble['trajectories'])
    plt.xlabel("Days")
    plt.ylabel("Infected count I(t)")
    plt.title(f"{title}\n"
              f"N={N}, n_runs={n_total}, extinctions={n_ext}/{n_total}")
    plt.legend(loc="upper right")
    plt.grid(True, alpha=0.3)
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

    #1 SIR with COVID-19 wild type parameters
    t, S, I, R = simulate_sir(N=10_000, I0=10, R0=2.5, infectious_period=7)
    plot_sir(t, S, I, R,
             title="SIR model - COVID-19 (R0=2.5, infectious period=7 days)",
             save_path=str(results_dir / "sir_first_run.png"))
    print(f"SIR peak day: {t[I.argmax()]:.0f}")
    print(f"SIR peak infected: {I.max():.0f} ({100*I.max()/10_000:.1f}%)")
    print(f"SIR attack rate: {R[-1]:.0f} ({100*R[-1]/10_000:.1f}%)")

    #2 SEIR with 5-day incubation
    t, S, E, I, R = simulate_seir(
        N=10_000, I0=10, R0=2.5, incubation_period=5, infectious_period=7
    )
    plot_seir(t, S, E, I, R,
              title="SEIR model - COVID-19 (R0=2.5, incubation=5d, infectious=7d)",
              save_path=str(results_dir / "seir_first_run.png"))
    print(f"SEIR peak I day: {t[I.argmax()]:.0f}, peak E day: {t[E.argmax()]:.0f}")
    print(f"SEIR attack rate: {R[-1]:.0f} ({100*R[-1]/10_000:.1f}%)")

    #3 R0 sweep on SIR
    plt.figure(figsize=(11, 6))
    for R0_val, color in [(1.5, "tab:green"), (2.5, "tab:orange"), (3.5, "tab:red")]:
        t, S, I, R = simulate_sir(N=10_000, I0=10, R0=R0_val, infectious_period=7, days=200)
        plt.plot(t, I, label=f"R0 = {R0_val}", color=color, linewidth=2)
        print(f"R0={R0_val}: peak {I.max():.0f} on day {t[I.argmax()]:.0f}, total infected {R[-1]:.0f}")
    plt.xlabel("Days")
    plt.ylabel("Infected count I(t)")
    plt.title("Effect of R0 on SIR dynamics (population=10 000)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    save_path = str(results_dir / "sir_R0_comparison.png")
    plt.savefig(save_path, dpi=120)
    print(f"Saved figure: {save_path}")
    plt.show()

    #4 Deterministic ODE vs stochastic Gillespie (small N)
    N_small = 500
    R0_test = 2.5
    n_runs = 100
    ensemble = gillespie_ensemble(
        n_runs=n_runs, N=N_small, I0=5, R0=R0_test,
        infectious_period=7, t_max=180.0, base_seed=42
    )
    t_det, S_det, I_det, R_det = simulate_sir(
        N=N_small, I0=5, R0=R0_test, infectious_period=7, days=180
    )
    plot_gillespie_vs_ode(
        ensemble, t_det, I_det, N=N_small,
        title=f"SIR: ODE vs. Gillespie (R0={R0_test}, N={N_small})",
        save_path=str(results_dir / "sir_ode_vs_gillespie.png")
    )
    peak_stoch = ensemble['I_grid'].max(axis=1)
    print(f"N={N_small} ODE peak: {I_det.max():.0f}, SSA mean: {peak_stoch.mean():.1f}, std: {peak_stoch.std():.1f}")
    print(f"N={N_small} extinctions: {ensemble['extinction_count']}/{n_runs}")

    #5 Kurtz convergence check on large N
    N_big = 10_000
    ensemble_big = gillespie_ensemble(
        n_runs=30, N=N_big, I0=50, R0=R0_test,
        infectious_period=7, t_max=180.0, base_seed=100
    )
    t_det2, S_det2, I_det2, R_det2 = simulate_sir(
        N=N_big, I0=50, R0=R0_test, infectious_period=7, days=180
    )
    plot_gillespie_vs_ode(
        ensemble_big, t_det2, I_det2, N=N_big,
        title="SIR: ODE vs. Gillespie (large N, Kurtz's theorem)",
        save_path=str(results_dir / "sir_ode_vs_gillespie_bigN.png")
    )
    peak_stoch_big = ensemble_big['I_grid'].max(axis=1)
    print(f"N={N_big} ODE peak: {I_det2.max():.0f}, SSA mean: {peak_stoch_big.mean():.1f}")
    print(f"N={N_big} relative difference: {100*abs(peak_stoch_big.mean() - I_det2.max())/I_det2.max():.2f}%")
