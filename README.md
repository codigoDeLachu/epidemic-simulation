# Epidemic simulation

University project for the **Modeling and simulation of systems** course
(Bartosz Lason, 2026).

Modular Python implementation of three complementary classes of epidemic models
plus external validation on real COVID-19 data:

1. **Compartmental models** (SIR, SEIR) — deterministic ODE integration (LSODA)
   and stochastic Gillespie SSA
2. **Network models** — SIR on graphs (Erdos-Renyi, Watts-Strogatz,
   Barabasi-Albert, configuration model) using event-driven Gillespie via EoN
3. **Agent-based model** — discrete-time SEIR on a contact graph, own
   implementation

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate         # Linux/Mac
# .venv\Scripts\Activate.ps1      # Windows

pip install -r requirements.txt

# Run any of the five modules; each generates plots in results/
python src/compartmental.py
python src/network.py
python src/agent.py
python src/interventions.py
python src/validation.py           # needs OWID data, see below

# Run all unit tests
pytest tests/ -v
```

## Repository layout

```
src/                       # Simulation modules
  compartmental.py         # SIR/SEIR (LSODA + Gillespie SSA)
  network.py               # Graph generators + EoN event-driven SIR
  agent.py                 # Discrete-time ABM SEIR on a graph
  interventions.py         # Non-pharmaceutical interventions (isolation,
                           # distancing, vaccination) for SEIR
  validation.py            # SEIR fit to OWID COVID-19 data (Poland)
tests/                     # 65 unit tests (pytest)
data/raw/                  # Raw input data (not committed)
data/processed/            # Preprocessed data
results/                   # Generated figures and numeric outputs (not committed)
```

## External data

The validation module (`src/validation.py`) expects the Our World in Data
COVID-19 dataset at `data/raw/owid-covid-data.csv`. Download it with:

```bash
mkdir -p data/raw
curl -L -o data/raw/owid-covid-data.csv \
    https://covid.ourworldindata.org/data/owid-covid-data.csv
```

The file is ~100 MB and is intentionally excluded from the repository via
`.gitignore`.
