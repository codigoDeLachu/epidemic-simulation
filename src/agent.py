import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from pathlib import Path


# State codes for agents
S_STATE, E_STATE, I_STATE, R_STATE = 0, 1, 2, 3
STATE_NAMES = ["Susceptible (S)", "Exposed (E)", "Infected (I)", "Recovered (R)"]


# ============================================================
# ABM simulation on graph
# Algorithm 4 from section 2.3 of the report
# ============================================================

def simulate_abm_seir(G, R0=2.5, incubation_period=5.0, infectious_period=7.0,
                     I0=10, days=180, dt=1.0, seed=None):
    #1 Convert R0 to per-edge transmission rate and progression rates
    rng = np.random.default_rng(seed)
    N = G.number_of_nodes()
    n_steps = int(days / dt) + 1

    gamma = 1.0 / infectious_period
    sigma = 1.0 / incubation_period
    k_mean = np.mean([d for _, d in G.degree()])
    tau = R0 * gamma / k_mean

    #2 Discrete-step transition probabilities: 1 - exp(-lambda * dt)
    p_expose_per_contact = 1.0 - np.exp(-tau * dt)
    p_progress = 1.0 - np.exp(-sigma * dt)
    p_recover = 1.0 - np.exp(-gamma * dt)

    #3 Initialize agent states and pick initial infected
    state = np.full(N, S_STATE, dtype=np.int8)
    nodes = list(G.nodes())
    initial_infected = rng.choice(nodes, size=min(I0, N), replace=False)
    for v in initial_infected:
        state[v] = I_STATE

    #4 Precompute adjacency lists (faster than nx.neighbors in inner loop)
    adj = [np.array(list(G.neighbors(v)), dtype=np.int32) for v in range(N)]

    #5 Preallocate time series
    t_arr = np.arange(n_steps) * dt
    S_arr = np.zeros(n_steps)
    E_arr = np.zeros(n_steps)
    I_arr = np.zeros(n_steps)
    R_arr = np.zeros(n_steps)

    #6 Main simulation loop
    for step in range(n_steps):
        S_arr[step] = np.sum(state == S_STATE)
        E_arr[step] = np.sum(state == E_STATE)
        I_arr[step] = np.sum(state == I_STATE)
        R_arr[step] = np.sum(state == R_STATE)

        #7 Early exit if epidemic died out
        if I_arr[step] == 0 and E_arr[step] == 0:
            S_arr[step:] = S_arr[step]
            R_arr[step:] = R_arr[step]
            break

        new_state = state.copy()

        #8 Phase 1: transmission I -> S along edges
        susceptibles = np.where(state == S_STATE)[0]
        for s_node in susceptibles:
            neighbors = adj[s_node]
            if len(neighbors) == 0:
                continue
            n_inf_neigh = int(np.sum(state[neighbors] == I_STATE))
            if n_inf_neigh > 0:
                p_total = 1.0 - (1.0 - p_expose_per_contact) ** n_inf_neigh
                if rng.random() < p_total:
                    new_state[s_node] = E_STATE

        #9 Phase 2: progression E -> I
        exposed = np.where(state == E_STATE)[0]
        if len(exposed) > 0:
            transitions = rng.random(len(exposed)) < p_progress
            new_state[exposed[transitions]] = I_STATE

        #10 Phase 3: recovery I -> R
        infecteds = np.where(state == I_STATE)[0]
        if len(infecteds) > 0:
            transitions = rng.random(len(infecteds)) < p_recover
            new_state[infecteds[transitions]] = R_STATE

        state = new_state

    return {
        "t": t_arr, "S": S_arr, "E": E_arr, "I": I_arr, "R": R_arr,
        "N": N, "tau": tau, "gamma": gamma, "sigma": sigma,
    }


def abm_ensemble(G_generator, n_runs=20, R0=2.5, incubation_period=5.0,
                 infectious_period=7.0, I0=10, days=180, dt=1.0, base_seed=0):
    #1 Prepare storage grids
    trajectories = []
    N_first = None
    n_steps = int(days / dt) + 1
    S_grid = np.zeros((n_runs, n_steps))
    E_grid = np.zeros((n_runs, n_steps))
    I_grid = np.zeros((n_runs, n_steps))
    R_grid = np.zeros((n_runs, n_steps))

    #2 Run n_runs simulations, each on a fresh graph
    for i in range(n_runs):
        G = G_generator(base_seed + i)
        if N_first is None:
            N_first = G.number_of_nodes()

        res = simulate_abm_seir(
            G, R0=R0,
            incubation_period=incubation_period,
            infectious_period=infectious_period,
            I0=I0, days=days, dt=dt,
            seed=base_seed + i * 1000,
        )
        trajectories.append(res)
        S_grid[i] = res["S"]
        E_grid[i] = res["E"]
        I_grid[i] = res["I"]
        R_grid[i] = res["R"]

    return {
        "trajectories": trajectories,
        "t": trajectories[0]["t"],
        "S_grid": S_grid, "E_grid": E_grid,
        "I_grid": I_grid, "R_grid": R_grid,
        "N": N_first,
    }


# ============================================================
# Plotting
# ============================================================

def plot_abm_run(res, title="Agent-based SEIR", save_path=None):
    plt.figure(figsize=(11, 6))
    plt.plot(res["t"], res["S"], color="tab:blue", linewidth=2, label="Susceptible (S)")
    plt.plot(res["t"], res["E"], color="tab:orange", linewidth=2, label="Exposed (E)")
    plt.plot(res["t"], res["I"], color="tab:red", linewidth=2, label="Infected (I)")
    plt.plot(res["t"], res["R"], color="tab:green", linewidth=2, label="Recovered (R)")
    plt.xlabel("Days")
    plt.ylabel("Number of agents")
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120)
        print(f"Saved figure: {save_path}")
    plt.show()


def plot_abm_vs_network(abm_ensemble_res, net_ensemble_res, N, R0, save_path=None):
    #1 Compute percentile bands for both methods
    t_grid_net = net_ensemble_res["t_grid"]
    I_net = net_ensemble_res["I_grid"]
    p50_net = np.percentile(I_net, 50, axis=0)
    p5_net = np.percentile(I_net, 5, axis=0)
    p95_net = np.percentile(I_net, 95, axis=0)

    t_abm = abm_ensemble_res["t"]
    I_abm = abm_ensemble_res["I_grid"]
    p50_abm = np.percentile(I_abm, 50, axis=0)
    p5_abm = np.percentile(I_abm, 5, axis=0)
    p95_abm = np.percentile(I_abm, 95, axis=0)

    #2 Plot both methods for comparison
    plt.figure(figsize=(11, 6))
    plt.fill_between(t_grid_net, p5_net, p95_net, color="tab:blue", alpha=0.2)
    plt.plot(t_grid_net, p50_net, color="tab:blue", linewidth=2,
             label="EoN (event-driven, 5-95 pctl)")
    plt.fill_between(t_abm, p5_abm, p95_abm, color="tab:red", alpha=0.2)
    plt.plot(t_abm, p50_abm, color="tab:red", linewidth=2, linestyle="--",
             label="ABM (discrete, dt=1d, 5-95 pctl)")
    plt.xlabel("Days")
    plt.ylabel("Infected count I(t)")
    plt.title(f"ABM (discrete time) vs EoN (Gillespie) - ER graph (N={N}, R0={R0})")
    plt.legend()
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

    #1 Single ABM run on ER graph
    G = nx.erdos_renyi_graph(1000, p=6/999, seed=42)
    res = simulate_abm_seir(G, R0=2.5, I0=10, days=180, seed=42)
    peak = res["I"].max()
    peak_day = res["t"][res["I"].argmax()]
    attack = res["R"][-1] / res["N"]
    print(f"ABM single run: peak I={peak:.0f} on day {peak_day:.0f}, attack={100*attack:.1f}%")
    plot_abm_run(
        res,
        title=f"ABM SEIR (ER graph, N={res['N']}, R0=2.5)",
        save_path=str(results_dir / "abm_single_run.png"),
    )

    #2 Ensemble of 20 ABM runs on ER graphs
    def gen_ER(seed):
        return nx.erdos_renyi_graph(1000, p=6/999, seed=seed)

    ens = abm_ensemble(gen_ER, n_runs=20, R0=2.5, I0=10, days=180, base_seed=100)
    peaks = ens["I_grid"].max(axis=1)
    print(f"ABM ensemble (n=20): peak I mean={peaks.mean():.1f}, std={peaks.std():.1f}, "
          f"median={np.median(peaks):.1f}")

    #3 ABM vs EoN comparison on same graph
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from network import network_ensemble

    ens_net = network_ensemble(
        kind="ER", n_runs=20, N=1000, I0=10, R0=2.5,
        infectious_period=7.0, t_max=180.0, base_seed=100, k_mean=6
    )
    peaks_net = ens_net["I_grid"].max(axis=1)
    print(f"ABM vs EoN: ABM={peaks.mean():.1f}, EoN={peaks_net.mean():.1f}, "
          f"diff={100*abs(peaks.mean() - peaks_net.mean())/peaks_net.mean():.2f}%")
    plot_abm_vs_network(
        ens, ens_net, N=1000, R0=2.5,
        save_path=str(results_dir / "abm_vs_eon_comparison.png"),
    )
