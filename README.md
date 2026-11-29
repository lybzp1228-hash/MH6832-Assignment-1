# MH6832 Assignment 1 — Portfolio optimization in a binomial market

Deadline: **2026-12-07 00:00 Singapore time (UTC+8)**, midnight ending Sunday 6 December.

## Setup

Tested with **CPython 3.13.7**, NumPy 2.5.3, Matplotlib 3.11.2 on Windows. Versions are also recorded in `results/validation_reproducibility.json`; `requirements.txt` pins both direct dependencies and all supporting packages from the freshly installed test environment. No input files, internet connection, external data, SciPy, or notebook are needed to run the three tasks after installing the dependencies.

Open a terminal **in this repository directory**. Install Python 3.13, then:

```text
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On macOS/Linux replace `.venv\Scripts\python.exe` in all commands with `.venv/bin/python` (create the environment with `python3.13 -m venv .venv`).

## Exact commands to reproduce each task

Each command works independently, without executing the other tasks first. Keep all three `.py` files together: Task 1 contains the shared market implementation; Task 2 imports it; Task 3 imports both. No task reads the bundled results to compute its answers.

```text
.venv\Scripts\python.exe task1.py --out results
.venv\Scripts\python.exe task2.py --out results
.venv\Scripts\python.exe task3.py --out results
```

Task 1 produces `results/value_iteration.pdf`, its PNG preview, and `task1.json`. Task 2 produces `results/policy_iteration.pdf`, its PNG preview, `table1.csv`, and `task2.json`. Task 3 produces `results/exploration_sensitivity.pdf`, its PNG preview, `table2.csv`, `task3.json`, and `validation_math.json`. Task 3 takes roughly a minute on the tested computer; speed varies. Assertions are enabled in normal Python execution; do not use `python -O`.

PDF plots are the figures used in the report. JSON files preserve full precision and all frozen checkpoint policies. Table 1 in the two-page report shows five of the seven wealth rows in the CSV. Table 2 reports the final ES and ε=0.05 policies, as the brief requests **one** final ε-greedy test policy. Both ε runs appear in Figure 3.

## Shared market and numerical conventions

- 10 independent stocks, independent across weeks; initial prices can all equal 1. Stock `i=1,...,10` has up probability `0.45 + 0.02*(i-1)`, up return `0.65`, down return `-0.35`.
- `L=10`, `x0=20`, `H=40`, `G={10,...,39}`, `alpha=0.05`, `gamma=0.95`.
- Menu order: `D10=(1,...,1)`, `D20=(2,...,2)`, `F10=(2,2,2,2,2,0,0,0,0,0)`, `C10=(0,...,0,10)`, `C20=(0,...,0,20)`. Holdings are dollar amounts, not weights or share counts. Feasibility is total holdings ≤ current wealth. Uninvested cash has zero return.
- Reward is `1-exp(-alpha*y)` using **pre-projection** wealth, including the exit trade. Below 10 is Low; at least 40 is High; otherwise floor to the grid. No fractional residual carries forward. Both terminal continuation values are zero. Rewards are scores and are never added to cash.
- Arithmetic for wealth and projection uses integer cents. Thus boundary decisions do not depend on binary floating-point rounding. Utility and linear algebra use float64.
- All 1,024 return vectors are enumerated for the exact model. Their probabilities are products of independent Bernoulli probabilities; infeasible actions are excluded from maximization.
- `D10` and `C10` at 20 have (mean, variance) dollar gains `(1.9,2.451)` and `(2.8,23.31)`. The latter offers a higher mean and substantially higher variance. All-up `D10` trades give `20 → 26 → 32 → 38 → High`, so High is reachable with positive probability. Eight consecutive all-down weeks force exit for every feasible policy; simulations run to actual exit without a cap.

## Algorithms and expected results

**Task 1.** Start `v0=0`, use synchronous Bellman sweeps, and stop at maximum sweep change ≤ `1e-10`. First-index argmax resolves ties. Expected: 179 sweeps, `v(20)=9.857004598489958`, action `D10`; Bellman residual approximately `7.85e-11`. The contraction-based value error bound is `eta/(1-gamma)=2e-9`.

**Task 2.** Start with `D10` everywhere. Evaluate each policy by solving `(I-gamma*P_pi)v=r_pi`, check residual < `1e-11`, then improve. Retain the current action if within `1e-12` of the maximum; otherwise choose the first maximizing menu entry. Stop when no action changes. Expected: five evaluations including the initial and final policies, four improvements; `v*(20)=9.857004598800048`. Maximum VI–PI difference is approximately `6.02e-10`; all 30 greedy choices agree. This final PI value is the Task 3 benchmark.

**Task 3.** Three independent runs, each with fresh `Q0=0`, counts zero, greedy initial policy `D10` at every state. Exact MC ties choose the first feasible menu entry. Every episode uses the previous episode's policy throughout; action values and policies update after exit. Compute discounted returns backwards, then walk forwards to update only the **first** occurrence of each state–action pair with its incremental sample mean. Improve at visited states only; leave unvisited states unchanged.

| Run | Fixed ε | Training seed | Initial state/action distribution |
|---|---:|---:|---|
| Exploring starts | 0 | 683201 | Uniform over all 130 feasible pairs, then deterministic policy |
| On-policy ε-greedy | 0.05 | 683202 | State 20; ε-greedy from the first action |
| On-policy ε-greedy | 0.20 | 683203 | State 20; ε-greedy from the first action |

All use NumPy `Generator(PCG64(seed))`, 50,000 episodes, checkpoints `[100,1000,5000,20000,50000]`. Training samples ten independent stock returns each week; it does not use exact-model values to update Q. Frozen checkpoint values are separately obtained from the known market law. For ES evaluate the deterministic policy; for ε runs evaluate the **actual ε-greedy policy**, including uniform randomization among all feasible actions.

Expected final gaps: `0.1036949174`, `0.5914696811`, `1.8209725393`. Greedy actions at 20, first → last checkpoint: `C10 → F10`, `D10 → D10`, `D10 → F10`. A single seeded trajectory per method is reported; it does not establish an across-seed ranking or asymptotic convergence. Learning curves need not be monotone.

Table 2 uses 10,000 **fresh** episodes per final policy from 20, with independent seeds 683211 (ES) and 683212 (ε=0.05). Expected rows `(low, high, mean weeks)` are `(0.0008,0.9992,24.6063)` and `(0.0009,0.9991,21.7069)`. This simulation retains exploration for ε=0.05. Lower exits are rare: their difference is within sampling noise. Exact absorbing-chain results and simulation standard errors are in `task3.json`; assertions compare them within six standard errors.

## Verification and a fresh reproduction

The default Task 3 command also generates `validation_math.json` with:

- An independently written scalar enumeration of transition probabilities and rewards, checking the vectorized environment to `1e-13`.
- Boundary, unrounded-reward and reachable-High checks, theoretical mean/variance checks, and a repeated-pair first-visit example.
- Re-evaluation of every frozen MC checkpoint, feasible-action checks and exact exit diagnostics.
- Initial-policy pilot: 1,000 episodes, seed 683200, mean 14.785 weeks, max 35.
- Exact optimization within each fixed-ε policy class, as a post-training diagnostic only: values 9.3080684118 and 8.1054441258. These separate persistent exploration cost from finite-training error.

To reproduce into a **new** folder, independently of the bundled figures:

```text
.venv\Scripts\python.exe task1.py --out reproduced
.venv\Scripts\python.exe task2.py --out reproduced
.venv\Scripts\python.exe task3.py --out reproduced
```

Compare the JSON and CSV files, and the three PDF figures, with `results/`. `results/validation_reproducibility.json` records two independent empty-folder runs of each task and their SHA-256 hashes. `results/validation_fresh_environment.json` records two further runs per task in a new virtual environment installed through pip. All generated task outputs matched byte-for-byte, including plots. On another operating system, library build or font installation, plot bytes and last-bit linear algebra results can differ: compare numeric values at `2e-9` accuracy for VI/PI and `1e-8` for checkpoint values, not arbitrary PDF metadata. Identical sampled outcomes require the tested Python/NumPy versions, seeds and unchanged random-call order.

## Compile the report

`report.tex` uses the supplied LaTeX template's document class, font size, margins, title and section structure, with prompts replaced and plots sized to fit two pages. All numbers refer to the generated files. The report is already compiled as `report.pdf`.

After generating the figures, compile from this directory with either:

```text
tectonic report.tex
```

or:

```text
pdflatex -interaction=nonstopmode -halt-on-error report.tex
pdflatex -interaction=nonstopmode -halt-on-error report.tex
```

Tectonic 0.17.0 was used for the supplied PDF; first use needs internet to fetch LaTeX packages. A normal TeX Live/MiKTeX installation or Overleaf can also compile it. Recheck the two-page limit after editing. The included Chinese study guide is for understanding and is **not** part of the two-page report.

## Submission

Upload these files to your own GitHub repository, make sure the instructor can access it, and submit its URL plus `report.pdf` to NTULearn before the deadline. Keep the three task files together. This package has not been published to GitHub or submitted to NTULearn. The report Remark is `None.` because no other student's work was used.
