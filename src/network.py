import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import EoN
from pathlib import Path


# ============================================================
# Graph generators
# ============================================================

def make_graph(kind, N, seed=None, **kwargs):
    rng = np.random.default_rng(seed)
    py_seed = None if seed is None else int(seed)

    if kind == "ER":
        #1 Erdos-Renyi: each edge with probability p
        if "k_mean" in kwargs:
            k_mean = kwargs["k_mean"]
            p = k_mean / (N - 1)
        else:
            p = kwargs.get("p", 0.01)
        G = nx.erdos_renyi_graph(N, p, seed=py_seed)

    elif kind == "WS":
        #1 Watts-Strogatz: small world network
        k = kwargs.get("k", 6)
        p_rew = kwargs.get("p_rew", 0.1)
        G = nx.watts_strogatz_graph(N, k, p_rew, seed=py_seed)

    elif kind == "BA":
        #1 Barabasi-Albert: scale-free, preferential attachment
        m = kwargs.get("m", 3)
        G = nx.barabasi_albert_graph(N, m, seed=py_seed)

    elif kind == "config":
        #1 Configuration model with given degree sequence or power law
        if "degree_seq" in kwargs:
            degree_seq = kwargs["degree_seq"]
        elif "power_law_exp" in kwargs:
            gamma_exp = kwargs["power_law_exp"]
            k_min = kwargs.get("k_min", 2)
            k_max = kwargs.get("k_max", int(np.sqrt(N)))
            ks = np.arange(k_min, k_max + 1)
            probs = ks.astype(float) ** (-gamma_exp)
            probs /= probs.sum()
            degree_seq = rng.choice(ks, size=N, p=probs).tolist()
        else:
            raise ValueError("config: pass 'degree_seq' or 'power_law_exp'")

        #2 Ensure degree sum is even, then build simple graph
        if sum(degree_seq) % 2 == 1:
            degree_seq[0] += 1
        multigraph = nx.configuration_model(degree_seq, seed=py_seed)
        G = nx.Graph(multigraph)
        G.remove_edges_from(nx.selfloop_edges(G))

    else:
        raise ValueError(f"Unknown topology: '{kind}'. Available: ER, WS, BA, config")

    return G


def graph_summary(G):
    degrees = [d for _, d in G.degree()]
    return {
        "N": G.number_of_nodes(),
        "E": G.number_of_edges(),
        "k_mean": np.mean(degrees),
        "k_max": max(degrees) if degrees else 0,
        "k_std": np.std(degrees),
        "clustering": nx.average_clustering(G),
        "components": nx.number_connected_components(G),
        "largest_cc": len(max(nx.connected_components(G), key=len)),
    }


# ============================================================
# SIR simulation on graph (uses EoN)
# Algorithm 3 from section 2.3 of the report
# ============================================================

def compute_tau(R0, k_mean, infectious_period):
    #1 Mean-field mapping: R0 = tau * k_mean / gamma
    gamma = 1.0 / infectious_period
    return R0 * gamma / k_mean


def simulate_network_sir(G, I0=10, R0=2.5, infectious_period=7.0,
                         t_max=180.0, seed=None):
    if seed is not None:
        np.random.seed(seed)

    #1 Convert R0 to per-edge transmission rate tau
    N = G.number_of_nodes()
    degrees = [d for _, d in G.degree()]
    k_mean = np.mean(degrees)
    tau = compute_tau(R0, k_mean, infectious_period)
    gamma = 1.0 / infectious_period

    #2 Sample initial infected nodes
    rng = np.random.default_rng(seed)
    all_nodes = list(G.nodes())
    initial_inf = rng.choice(all_nodes, size=min(I0, N), replace=False).tolist()

    #3 Run event-driven Gillespie on graph (EoN.fast_SIR)
    t, S, I, R = EoN.fast_SIR(
        G, tau=tau, gamma=gamma,
        initial_infecteds=initial_inf,
        tmax=t_max,
    )
    return t, S, I, R


def network_ensemble(kind, n_runs=30, N=1000, I0=10, R0=2.5,
                     infectious_period=7.0, t_max=180.0,
                     base_seed=0, **graph_kwargs):
    #1 Prepare storage and interpolation grid
    trajectories = []
    t_grid = np.arange(0, t_max + 1.0, 1.0)
    S_grid = np.zeros((n_runs, len(t_grid)))
    I_grid = np.zeros((n_runs, len(t_grid)))
    R_grid = np.zeros((n_runs, len(t_grid)))
    k_means = []
    extinction_count = 0

    #2 Run n_runs simulations, each on a fresh graph
    for i in range(n_runs):
        G = make_graph(kind, N=N, seed=base_seed + i, **graph_kwargs)
        k_means.append(np.mean([d for _, d in G.degree()]))

        t_e, S_e, I_e, R_e = simulate_network_sir(
            G, I0=I0, R0=R0, infectious_period=infectious_period,
            t_max=t_max, seed=base_seed + i * 1000
        )
        trajectories.append((t_e, S_e, I_e, R_e))

        #3 Step-wise interpolation to daily grid
        idx = np.searchsorted(t_e, t_grid, side='right') - 1
        idx = np.clip(idx, 0, len(t_e) - 1)
        S_grid[i] = S_e[idx]
        I_grid[i] = I_e[idx]
        R_grid[i] = R_e[idx]

        #4 Count extinction cases
        if I_e[-1] == 0 and R_e[-1] < 0.1 * N:
            extinction_count += 1

    return {
        'kind': kind,
        'trajectories': trajectories,
        't_grid': t_grid,
        'S_grid': S_grid,
        'I_grid': I_grid,
        'R_grid': R_grid,
        'k_mean_avg': np.mean(k_means),
        'extinction_count': extinction_count,
    }


# ============================================================
# Plotting
# ============================================================

TOPOLOGY_COLORS = {
    "ER": "tab:blue",
    "WS": "tab:orange",
    "BA": "tab:red",
    "config": "tab:green",
}

TOPOLOGY_NAMES = {
    "ER": "Erdos-Renyi (random)",
    "WS": "Watts-Strogatz (small world)",
    "BA": "Barabasi-Albert (scale-free)",
    "config": "Configuration model",
}


def plot_topology_comparison(ensembles, N, R0, title=None, save_path=None):
    plt.figure(figsize=(11, 6))

    #1 Plot median and 5-95 percentile band per topology
    for ens in ensembles:
        kind = ens['kind']
        color = TOPOLOGY_COLORS.get(kind, "gray")
        name = TOPOLOGY_NAMES.get(kind, kind)
        t_grid = ens['t_grid']
        I_grid = ens['I_grid']
        p50 = np.percentile(I_grid, 50, axis=0)
        p5 = np.percentile(I_grid, 5, axis=0)
        p95 = np.percentile(I_grid, 95, axis=0)
        plt.fill_between(t_grid, p5, p95, color=color, alpha=0.2)
        plt.plot(t_grid, p50, color=color, linewidth=2,
                 label=f"{name} (k_mean={ens['k_mean_avg']:.1f})")

    if title is None:
        title = f"Effect of graph topology on SIR dynamics (N={N}, R0={R0})"
    plt.xlabel("Days")
    plt.ylabel("Infected count I(t) - median with 5-95 pctl band")
    plt.title(title)
    plt.legend(loc="upper right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=120)
        print(f"Saved figure: {save_path}")
    plt.show()


def plot_degree_distributions(N=5000, save_path=None):
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))

    #1 Compare degree histograms for four topologies
    configs = [
        ("ER", {"k_mean": 6}),
        ("WS", {"k": 6, "p_rew": 0.1}),
        ("BA", {"m": 3}),
        ("config", {"power_law_exp": 2.5, "k_min": 2, "k_max": 100}),
    ]

    for ax, (kind, kwargs) in zip(axes, configs):
        G = make_graph(kind, N=N, seed=42, **kwargs)
        degs = [d for _, d in G.degree()]
        k_mean = np.mean(degs)
        ax.hist(degs, bins=30, color=TOPOLOGY_COLORS[kind],
                edgecolor="black", alpha=0.8)
        ax.set_title(f"{TOPOLOGY_NAMES[kind]}\n(N={N}, k_mean={k_mean:.1f})")
        ax.set_xlabel("Degree k")
        ax.set_ylabel("Number of nodes")
        ax.grid(True, alpha=0.3)

    plt.suptitle("Degree distributions for four graph topologies", fontsize=13)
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

    graphs_config = [
        ("ER", {"k_mean": 6}),
        ("WS", {"k": 6, "p_rew": 0.1}),
        ("BA", {"m": 3}),
        ("config", {"power_law_exp": 2.5, "k_min": 2, "k_max": 50}),
    ]

    #1 Print graph statistics
    for kind, kwargs in graphs_config:
        G = make_graph(kind, N=1000, seed=42, **kwargs)
        s = graph_summary(G)
        print(f"{kind:6s}: |V|={s['N']}, |E|={s['E']}, "
              f"k_mean={s['k_mean']:.2f}, k_max={s['k_max']}, "
              f"clustering={s['clustering']:.3f}, CC={s['components']}")

    #2 Degree distributions figure
    plot_degree_distributions(
        N=5000,
        save_path=str(results_dir / "network_degree_distributions.png")
    )

    #3 SIR dynamics on 4 topologies
    N_sim = 1000
    R0_sim = 2.5
    n_runs_sim = 30

    ensembles = []
    for kind, kwargs in graphs_config:
        ens = network_ensemble(
            kind=kind, n_runs=n_runs_sim, N=N_sim,
            I0=10, R0=R0_sim, infectious_period=7.0, t_max=180.0,
            base_seed=100, **kwargs
        )
        ensembles.append(ens)

        peaks = ens['I_grid'].max(axis=1)
        attack_rates = ens['R_grid'][:, -1] / N_sim
        print(f"{kind:6s} peak I: mean={peaks.mean():.1f}, std={peaks.std():.1f}, "
              f"attack={100*attack_rates.mean():.1f}%, "
              f"extinctions={ens['extinction_count']}/{n_runs_sim}")

    plot_topology_comparison(
        ensembles, N=N_sim, R0=R0_sim,
        save_path=str(results_dir / "network_topology_comparison.png")
    )
