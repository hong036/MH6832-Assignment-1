# MH6832 Assignment 1 — Portfolio optimization in a binomial market

## Setup

Recommended Python versions: 3.11–3.14 (NumPy 2.3.5 and Matplotlib 3.10.8, pinned in `requirements.txt`). Tested successfully with Python 3.14.10 on Windows (Command Prompt). Download or clone the repository, extract it if needed, and open a terminal in the repository root (the folder containing `market.py` and `requirements.txt`). All commands below are run from that folder. No external data or network access is required after installing dependencies.

Choose the setup commands for your operating system. Install Python 3.14 if necessary. If using another version within the recommended range, replace `3.14` in the commands below with your installed version (e.g. `py -3.13` on Windows or `python3.13` on macOS/Linux).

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

If PowerShell blocks activation, use the Command Prompt instructions instead.

### macOS / Linux

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The Windows Command Prompt setup has been verified. The PowerShell, macOS and Linux alternatives are provided for convenience but have not been independently tested.

## Reproduce results

```sh
python task1_value_iteration.py
python task2_policy_iteration.py
python task3_monte_carlo.py
```

Run each independently; Task 3 computes its own policy-iteration benchmark and does not depend on output from Task 1 or 2. Matplotlib uses a non-interactive backend. Each script overwrites its corresponding figure in the repository root and prints its numerical results to the console. Task 3 runs 150,000 training episodes and 21,000 test/pilot episodes; runtime depends on the hardware.

| Task | Method | Output |
|---|---|---|
| Task 1 | Synchronous Bellman optimality updates, starting at zero | `value_iteration.pdf`; final value, greedy portfolio, sweep count and portfolio moments |
| Task 2 | Exact linear-system evaluation followed by greedy improvement | `policy_iteration.pdf`; policy-round values, selected portfolio histories and comparison with Task 1 |
| Task 3 | First-visit MC control, exploring starts and two fixed epsilon policies | `exploration_sensitivity.pdf`; checkpoint gaps and greedy choices, exploration reference gaps, pilot and fresh exit statistics |

### Optional verification

Standard verification:

```sh
python verify_results.py
```

Alternatively, run full verification, which includes
the standard checks and repeats the Monte Carlo experiments:

```sh
python verify_results.py --full
```

`verify_results.py` runs regression checks without modifying any task script or figure. The default run checks the market setup, the exact transition kernel (checked against an independent enumeration, including both exit probabilities), raw-wealth rewards, floor projection at the grid boundaries, the value-iteration and policy-iteration results, Table 1, the epsilon-greedy reference gaps, and a controlled example confirming first-visit (not every-visit) updates. `--full` also repeats the seeded Monte Carlo runs and checks every Figure 3 checkpoint gap, the greedy choices at the first and last checkpoints, the pilot and both Table 2 rows (about the same runtime as Task 3). The script prints `PASS` for each check and exits with an error if any check fails. It is not required to reproduce the report.

## Model and reproducibility
`market.py` defines the common 10-stock market, 40-state wealth grid, four portfolios and utility parameters. Returns are independent across stocks and weeks. Dollar holdings and percentage returns give integer-cent wealth increments, so exit and floor projection are exact even at grid boundaries; the reward uses unprojected wealth. Terminal continuation values are zero. Tasks 1 and 2 enumerate all 1,024 joint outcomes. Task 3 samples independent Bernoulli returns rather than using the enumerated transition probabilities for training. The transition model is used only for exact checkpoint evaluation, the benchmark and the additional exploration reference calculations, not for Monte Carlo training.

| Market parameter | Value |
|---|---|
| Number of stocks | 10 |
| Lower wealth boundary | 80 |
| Initial wealth | 100 |
| Upper wealth boundary | 120 |
| Wealth grid | Integers from 80 to 119 |
| Risk aversion (alpha) | 0.01 |
| Weekly discount factor (gamma) | 0.95 |
| Joint weekly return outcomes | 1,024 |

Portfolio A invests $4 per stock, B invests $8 per stock, C invests $16 in each of stocks 6–10, and D invests $20 in each of stocks 6–10. Feasibility is determined by current wealth. Initial policy for Task 2 chooses the last feasible portfolio; ties within 1e-12 retain the current action. Task 1 stops at a maximum sweep difference of 1e-10. Task 3 initializes action values to zero and selects the first feasible action in menu order on a tie; its starting policies are deterministic A for exploring starts (ES) and epsilon-greedy around A for the other runs. ES samples uniformly from all feasible state-action pairs; epsilon runs start at $100. Only first visits are used in sample mean updates. Episodes end at exit without an artificial time limit. The action and market random streams use NumPy's default_rng with seeds s and s+10000, respectively. Training seeds are 101, 102 and 103; pilot seed 2026; fresh test seeds 201 and 202. Checkpoints: 100, 1000, 5000, 10000, 50000. The two epsilon values are .05 and .20. Fresh evaluation uses 10,000 episodes per policy; checkpoint evaluation uses the exact frozen policy including exploration.

The optimal policy can favor remaining in the market rather than maximizing immediate expected profit because the objective includes utility in every week up to exit.

## Expected results

The following numerical results were reproduced on Windows using Python 3.14.10. Figures are generated locally and can be compared with the submitted report. Minor floating-point differences in the last digits may occur on other platforms.

### Task 1 — Figure 1

- Sweeps: 371
- Value at initial wealth: 12.6824852428
- Greedy portfolio at initial wealth: A

### Task 2 — Figure 2 and Table 1

- Policy-round values (rounds 0–4): 5.28410491, 12.63983527, 12.68040146, 12.68246651, 12.68248524.
- Benchmark value at initial wealth: 12.6824852441.
- Maximum absolute difference from Task 1 across all wealth states: 1.44e-09; policy differences: 0.

| Wealth | Round 0 | Round 1 | Round 2 | Round 3 | Round 4 |
|---:|:---:|:---:|:---:|:---:|:---:|
| 80 | C | C | C | C | C |
| 90 | C | A | C | B | B |
| 100 | D | A | A | A | A |
| 110 | D | A | A | A | A |
| 119 | D | A | A | A | A |

### Task 3 — Figure 3 and Table 2

Pilot: 1,000 episodes, epsilon = 0.20, mean weeks to exit = 69.278.

| Training episodes | Exploring starts gap | Epsilon = 0.05 gap | Epsilon = 0.20 gap |
|---:|---:|---:|---:|
| 100 | 0.102369 | 0.845176 | 2.187454 |
| 1,000 | 0.177585 | 0.413243 | 1.662328 |
| 5,000 | 0.121877 | 0.474520 | 1.317845 |
| 10,000 | 0.098951 | 0.355035 | 1.164410 |
| 50,000 | 0.048421 | 0.336161 | 1.146259 |

Greedy portfolios at the first and last checkpoints: exploring starts A to B; epsilon = 0.05 D to B; epsilon = 0.20 B to A.

Additional exploration reference gaps, printed before training:

- Epsilon = 0.05: 0.28398
- Epsilon = 0.20: 1.27572

These references are obtained by exact evaluation of epsilon-greedy policies constructed around the optimal deterministic policy. They are not necessarily optimal epsilon-soft policies and do not provide an exact decomposition of exploration cost and finite-training error.

Fresh testing (10,000 episodes per policy):

| Metric | Exploring starts | Epsilon = 0.05 |
|---|---:|---:|
| Lower exit fraction | 0.0031 | 0.0034 |
| Upper exit fraction | 0.9969 | 0.9966 |
| Mean weeks to exit | 117.4178 | 101.6773 |
