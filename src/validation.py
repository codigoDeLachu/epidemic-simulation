import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import odeint
from scipy.optimize import minimize
from pathlib import Path


DEFAULT_OWID_PATH = (
    Path(__file__).parent.parent / "data" / "raw" / "owid-covid-data.csv"
)


# ============================================================
# Data loading
# ============================================================

def load_owid_wave(country="Poland", start_date="2020-09-01",
                    end_date="2021-01-31", owid_path=DEFAULT_OWID_PATH):
    #1 Load OWID CSV with required columns only
    df = pd.read_csv(
        owid_path,
        usecols=["location", "date", "new_cases_smoothed", "population"]
    )

    #2 Filter by country and date range
    df = df[df.location == country].copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df[(df.date >= start_date) & (df.date <= end_date)]
    df = df.dropna(subset=["new_cases_smoothed"])

    #3 Sort and add day index relative to first date
    df = df.sort_values("date").reset_index(drop=True)
    df["day"] = (df.date - df.date.min()).dt.days
    return df[["date", "day", "new_cases_smoothed", "population"]]


# ============================================================
# SEIR model with daily incidence output
# ============================================================

def _seir_rhs(y, t, beta, sigma, gamma, N):
    S, E, I, R = y
    dS = -beta * S * I / N
    dE = beta * S * I / N - sigma * E
    dI = sigma * E - gamma * I
    dR = gamma * I
    return dS, dE, dI, dR


def simulate_seir_with_incidence(R0, N, I0, incubation_period=5.0,
                                  infectious_period=7.0, days=180):
    #1 Convert R0 to rate constants
    gamma = 1.0 / infectious_period
    sigma = 1.0 / incubation_period
    beta = R0 * gamma

    #2 Initial conditions (E0 = I0 for symmetric start)
    E0 = I0
    S0 = N - E0 - I0
    y0 = (S0, E0, I0, 0.0)

    #3 Integrate ODE
    t = np.arange(days + 1)
    result = odeint(_seir_rhs, y0, t, args=(beta, sigma, gamma, N))
    S, E, I, R = result.T

    #4 Daily incidence = flow from E to I
    daily_incidence = sigma * E
    return t, S, E, I, R, daily_incidence


# ============================================================
# Parameter fitting
# ============================================================

def _loss_seir(params, observed, N, days, incubation_period, infectious_period):
    #1 Unpack parameters (log-space parameterization for stability)
    R0, log_I0, log_k_report = params
    I0 = np.exp(log_I0)
    k_report = 1.0 / (1.0 + np.exp(-log_k_report))

    #2 Reject unreasonable parameter values
    if R0 <= 0 or R0 > 10 or I0 < 0.1:
        return 1e18

    #3 Simulate and compute squared residuals
    try:
        _, _, _, _, _, incidence = simulate_seir_with_incidence(
            R0=R0, N=N, I0=I0,
            incubation_period=incubation_period,
            infectious_period=infectious_period,
            days=days,
        )
    except Exception:
        return 1e18

    predicted = k_report * incidence[:len(observed)]
    residuals = predicted - observed
    return np.sum(residuals ** 2)


def fit_seir_to_data(observed, N, incubation_period=5.0, infectious_period=7.0,
                     R0_init=1.5, I0_init=100.0, k_report_init=0.3):
    #1 Prepare initial parameter vector (log-space for I0 and k_report)
    days = len(observed) - 1
    x0 = [R0_init, np.log(I0_init),
          np.log(k_report_init / (1 - k_report_init))]

    #2 Minimize squared residuals with Nelder-Mead
    res = minimize(
        _loss_seir, x0,
        args=(observed, N, days, incubation_period, infectious_period),
        method="Nelder-Mead",
        options={"xatol": 1e-4, "fatol": 1e-2, "maxiter": 5000},
    )

    #3 Decode fitted parameters
    R0_hat, log_I0, log_k = res.x
    I0_hat = float(np.exp(log_I0))
    k_report_hat = float(1.0 / (1.0 + np.exp(-log_k)))

    #4 Simulate at optimum and evaluate metrics
    _, _, _, _, _, incidence = simulate_seir_with_incidence(
        R0=R0_hat, N=N, I0=I0_hat,
        incubation_period=incubation_period,
        infectious_period=infectious_period,
        days=days,
    )
    predicted = k_report_hat * incidence[:len(observed)]
    metrics = compute_metrics(observed, predicted)

    return {
        "R0": float(R0_hat),
        "I0": I0_hat,
        "k_report": k_report_hat,
        "predicted": predicted,
        "nrmse": metrics["nrmse"],
        "r2": metrics["r2"],
        "success": res.success,
        "opt_message": res.message,
    }


def compute_metrics(observed, predicted):
    obs = np.asarray(observed, dtype=float)
    pred = np.asarray(predicted, dtype=float)

    #1 RMSE and NRMSE (normalized by mean of observations)
    residuals = obs - pred
    rmse = np.sqrt(np.mean(residuals ** 2))
    nrmse = rmse / obs.mean() if obs.mean() > 0 else float("inf")

    #2 Coefficient of determination R^2
    ss_res = np.sum(residuals ** 2)
    ss_tot = np.sum((obs - obs.mean()) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    return {"rmse": float(rmse), "nrmse": float(nrmse), "r2": float(r2)}


# ============================================================
# Plotting
# ============================================================

def plot_fit(dates, observed, predicted, params, country="Poland",
             wave_name="fall 2020 wave", save_path=None):
    fig, ax = plt.subplots(figsize=(12, 6))

    #1 Plot observed data as points and fitted model as line
    ax.plot(dates, observed, "o", markersize=3, color="tab:blue",
            label="OWID (observed)", alpha=0.7)
    ax.plot(dates, predicted, "-", color="tab:red", linewidth=2,
            label="SEIR (fitted model)")

    ax.set_xlabel("Date")
    ax.set_ylabel("Daily new cases (7-day smoothed)")
    title = f"SEIR validation on OWID data: {country}, {wave_name}"
    ax.set_title(title)
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)

    #2 Add parameter box on the plot
    txt = (
        f"$R_0$ = {params['R0']:.2f}\n"
        f"$I_0$ = {params['I0']:.0f}\n"
        f"k_report = {params['k_report']:.3f}\n"
        f"NRMSE = {params['nrmse']:.3f}\n"
        f"$R^2$ = {params['r2']:.3f}"
    )
    ax.text(0.02, 0.98, txt, transform=ax.transAxes,
            fontsize=11, verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.85))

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

    #1 Load Poland fall 2020 wave
    df = load_owid_wave(
        country="Poland",
        start_date="2020-09-01",
        end_date="2021-01-31",
    )
    print(f"Poland fall 2020: {len(df)} days, "
          f"{df.date.min().date()} -> {df.date.max().date()}, "
          f"population={df.population.iloc[0]:,}")
    print(f"peak daily cases: {df.new_cases_smoothed.max():.0f} "
          f"on {df.loc[df.new_cases_smoothed.idxmax(), 'date'].date()}")

    observed = df.new_cases_smoothed.values
    N = int(df.population.iloc[0])

    #2 Fit SEIR to the wave
    fit = fit_seir_to_data(
        observed, N=N,
        incubation_period=5.0,
        infectious_period=7.0,
        R0_init=1.3, I0_init=1000.0, k_report_init=0.3,
    )
    print(f"fall 2020 fit: R0={fit['R0']:.3f}, I0={fit['I0']:.0f}, "
          f"k_report={fit['k_report']:.3f} ({100*fit['k_report']:.1f}%), "
          f"NRMSE={fit['nrmse']:.3f}, R^2={fit['r2']:.3f}")

    #3 Plot model vs data
    plot_fit(
        df.date, observed, fit["predicted"], fit,
        country="Poland",
        wave_name="fall 2020 wave",
        save_path=str(results_dir / "validation_owid_poland_fall2020.png"),
    )

    #4 Second fit: Omicron wave (comparison)
    df2 = load_owid_wave(
        country="Poland",
        start_date="2021-12-15",
        end_date="2022-04-15",
    )
    observed2 = df2.new_cases_smoothed.values
    N = int(df2.population.iloc[0])

    fit2 = fit_seir_to_data(
        observed2, N=N,
        incubation_period=3.5,
        infectious_period=5.0,
        R0_init=3.0, I0_init=5000.0, k_report_init=0.1,
    )
    print(f"Omicron fit: R0={fit2['R0']:.3f}, I0={fit2['I0']:.0f}, "
          f"k_report={fit2['k_report']:.3f}, "
          f"NRMSE={fit2['nrmse']:.3f}, R^2={fit2['r2']:.3f}")

    plot_fit(
        df2.date, observed2, fit2["predicted"], fit2,
        country="Poland",
        wave_name="Omicron wave (Jan-Apr 2022)",
        save_path=str(results_dir / "validation_owid_poland_omicron2022.png"),
    )
