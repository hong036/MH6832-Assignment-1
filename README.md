# MH6832 Assignment 1 — Portfolio optimization in a binomial market

## Setup
Tested with Python 3.14.10 on Windows. All commands are run from the repository root. No external data or network access is required after installing dependencies.

### Windows (Command Prompt)

```bat
py -3.14 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
```

### Windows (PowerShell)

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### macOS / Linux

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Reproduce results

```sh
python task1_value_iteration.py
python task2_policy_iteration.py
python task3_monte_carlo.py
```

Run each independently; Task 3 computes its own policy-iteration benchmark and does not depend on output from Task 1 or 2. Matplotlib uses a non-interactive backend. Each script overwrites its corresponding figure in the repository root and prints its numerical results to the console. Task 3 runs 150,000 training episodes and may take several minutes depending on hardware.

| Command | Method | Output |
|---|---|---|
| Task 1 | Synchronous Bellman optimality updates, starting at zero | `value_iteration.pdf`; final value, greedy portfolio, sweep count and portfolio moments |
| Task 2 | Exact linear-system evaluation followed by greedy improvement | `policy_iteration.pdf`; policy-round values, selected portfolio histories and comparison with Task 1 |
| Task 3 | First-visit MC control, exploring starts and two fixed epsilon policies | `exploration_sensitivity.pdf`; checkpoint gaps and greedy choices, pilot and fresh exit statistics |

## Model and reproducibility
`market.py` defines the common 10-stock market, 40-state wealth grid, four portfolios and utility parameters. Returns are independent across stocks and weeks. Dollar holdings and percentage returns give integer-cent wealth increments, so exit and floor projection are exact even at grid boundaries; the reward uses unprojected wealth. Terminal continuation values are zero. Tasks 1 and 2 enumerate all 1,024 joint outcomes. Task 3 samples independent Bernoulli returns rather than using the enumerated transition probabilities for training. The transition model is used only for checkpoint evaluation and the benchmark.

Portfolio A invests $4 per stock, B invests $8 per stock, C invests $16 in each of stocks 6–10, and D invests $20 in each of stocks 6–10. Feasibility is determined by current wealth. Initial policy for Task 2 chooses the last feasible portfolio; ties within 1e-12 retain the current action. Task 1 stops at a maximum sweep difference of 1e-10. Task 3 initializes action values to zero and selects the first feasible action in menu order on a tie; its starting policies are deterministic A for ES and epsilon-greedy around A for the other runs. ES samples uniformly from all feasible state-action pairs; epsilon runs start at $100. Only first visits are used in sample mean updates. Episodes end at exit without an artificial time limit. The action and market random streams use NumPy's default_rng with seeds s and s+10000, respectively. Training seeds are 101, 102 and 103; pilot seed 2026; fresh test seeds 201 and 202. Checkpoints: 100, 1000, 5000, 10000, 50000. The two epsilon values are .05 and .20. Fresh evaluation uses 10,000 episodes per policy; checkpoint evaluation uses the exact frozen policy including exploration.

The optimal policy can favor remaining in the market rather than maximizing immediate expected profit because the objective includes utility in every week up to exit.
