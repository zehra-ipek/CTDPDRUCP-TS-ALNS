# CTDPDRUCP Optimization Framework

## 1. Project Overview

This interdisciplinary Computer Engineering and Industrial Engineering project at Istinye University investigates coordinated truck-drone delivery and pickup operations under customer presence uncertainty (CTDPDRUCP).

The proposed TS-ALNS approach combines Tabu Search with Adaptive Large Neighborhood Search. The selected E2 implementation uses diversified repair through restricted candidate lists, variable removal counts and vehicle pair elimination. Its performance is evaluated against alternative heuristic algorithms.

## 2. Implemented Algorithms

| Algorithm | Identifier |
|---|---|
| Pure Ant Colony Optimization | `pure_aco` |
| Pure Adaptive Large Neighborhood Search | `pure_alns` |
| Hybrid ACO-ALNS | `aco_alns` |
| Proposed hybrid TS-ALNS (E2) | `ts_alns` |

## 3. Main Features

- EFPRC initial solution construction and coordinated truck-drone routing.
- Simultaneous delivery and pickup, capacity, battery, synchronization and time-window constraints.
- Hierarchical feasibility evaluation and feasible best-solution protection.
- Variable removal counts, diversified repair, tabu memory, aspiration, intensification and vehicle pair elimination.
- Online reactive optimization and paired Monte Carlo experiments using common random numbers.
- Batch experimentation, checkpoints, configuration preservation and result validation.
- Desktop GUI with execution logs, route visualization, convergence history, saved stochastic results and CSV export.

## 4. Project Structure

| Directory | Description |
|---|---|
| `src/` | Optimization algorithms and application modules |
| `tests/` | Automated tests |
| `experiments/` | Research experiment scripts |
| `ARCHITECTURE/` | Software architecture diagrams |
| `DATA/` | Configurations, datasets and experimental outputs |
| `DATA/Final_Experiments/` | Final experiment records |
| `RESULTS/` | Generated results |
| `examples/` | Example problem instances |
| `FREEZE/` | Preserved algorithm versions, if included |
| `archive/` | Historical development material, if included |
| `GUI_Tests/` | GUI test evidence, if included |

## 5. System Requirements and Installation

The development environment was validated on macOS with Python 3.14 and Tkinter 8.6. Other operating systems and clean installations have not been independently validated.

From the project root, create and activate an isolated environment (macOS/Linux shell):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -c "import tkinter; print(tkinter.TkVersion)"
```

On Windows, the equivalent activation command in Command Prompt is `.venv\Scripts\activate.bat`. Tkinter must be available in the installed Python distribution; it is not installed by the requirements file.

Pinned dependencies:

| Package | Version |
|---|---|
| numpy | 2.4.0 |
| matplotlib | 3.10.8 |
| openpyxl | 3.1.5 |
| pytest | 9.0.1 |

## 6. Running the Graphical Interface

From the project root:

```bash
python3 src/optimizer_gui.py
```

For a short demonstration:

1. Select `examples/deterministic/small_18c_2v_seed1.json` as the instance.
2. Select `DATA/Parameter Settings/S_N100/config_used.json` as the configuration.
3. Choose `ts_alns` and enter seed `0`.
4. Enable **Quick test (not official)**.
5. Click **Run optimization**.
6. Inspect the result summary and the tabs below.

| Tab | Purpose |
|---|---|
| Execution log | Optimization messages and execution details |
| Routes | Initial EFPRC and optimized truck-drone routes |
| Convergence | Recorded best and current objective values |
| Stochastic results | Charts loaded from a saved Monte Carlo summary CSV |

The result summary displays initial and final costs, solver time, percentage improvement, feasibility and active vehicle pairs. Solid lines represent truck routes; dashed lines represent drone sorties. Use **Stop** to terminate a running optimization and **Export CSV** to save a completed result.

For the stochastic tab, select the supplied `monte_carlo_summary.csv` using the Open Monte Carlo summary CSV button. This tab visualizes previously computed results; it does not launch a live simulation. The saved stochastic experiment uses a separate 15-customer instance, not the 18-customer GUI demonstration instance.

In the tested 18-customer Quick Mode demonstration, TS-ALNS reduced the objective from approximately 65.6510 to 38.2963 (41.67%) and active vehicle pairs from two to one. Quick Mode uses reduced search settings and must not be treated as an official benchmark.

## 7. Automated Testing

Run the full configured test suite from the project root:

```bash
python3 -m pytest -q
```

Final development-machine result (14 December 2026): **58 passed in 26.82 seconds**.

GUI testing also covered algorithm selection, route visualization, missing-file handling, cancellation and CSV export. Convergence and saved stochastic visualization were demonstrated in the final GUI version. Cancellation and CSV export were tested in an earlier GUI revision and should be rechecked in the final revision. Automated test success does not imply exhaustive GUI coverage or mathematical proof of correctness.

## 8. Running Experiments

Inspect the supported batch options:

```bash
python3 src/batch_runner.py --help
```

Example natural-budget experiment using all four algorithms on a small instance:

```bash
PYTHONPATH=src python3 src/batch_runner.py \
  --instance examples/deterministic/small_8c_1v_seed1.json \
  --output DATA/Reproduction/Small_Natural_Demo \
  --seeds 0 --algorithms pure_aco pure_alns aco_alns ts_alns \
  --budget-mode natural
```

Example equal-time experiment:

```bash
PYTHONPATH=src python3 src/batch_runner.py \
  --instance examples/deterministic/small_8c_1v_seed1.json \
  --output DATA/Reproduction/Small_Equal_Demo \
  --seeds 0 --algorithms pure_aco pure_alns aco_alns ts_alns \
  --budget-mode equal --time-limit 120
```

Natural-budget experiments use the algorithms' configured stopping criteria. Equal-time experiments impose a common maximum optimization time; algorithms may terminate earlier. Initial solution construction is excluded from the shared optimization budget. Use separate output directories to preserve existing experimental records. Larger instances can require substantial execution time.

Stochastic and development experiment options:

```bash
PYTHONPATH=src:experiments python3 experiments/run_stochastic.py --help
PYTHONPATH=src:experiments python3 experiments/stochastic_decision_gate.py --help
PYTHONPATH=src:experiments python3 experiments/e2_validation.py --help
```

## 9. Reporting and Visualization

```bash
python3 src/central_report.py --help
python3 src/final_visualization.py --help
```

The experiment outputs preserve costs, runtimes, stopping reasons, convergence records and solution verification information. Consult the corresponding run manifests and CSV files when reproducing or reporting results.

## 10. Experimental Status and Scope

The completed experiment inventory includes:

| Experiment group | Completed algorithm runs |
|---|---:|
| Small, natural budget | 84 |
| Small, equal-time budget | 84 |
| Medium, natural-budget pure ACO and pure ALNS | 36 |
| Medium, partial equal-time comparison | 26 |
| Medium, natural-budget TS-ALNS (30, 40 and 50 customers) | 9 |
| Total | 239 |

The small-scale comparison covers 21 instances and four algorithms under each budget protocol. The medium-scale comparison is partial and is not a balanced four-algorithm benchmark across all instances. The 239 records are algorithm runs, not 239 distinct problem instances or independent random seeds.

Additional validation includes EFPRC checks across 57 problem instances and 1,000 Monte Carlo algorithm-trial evaluations: five uncertainty profiles (S0-S4), two hybrid algorithms and 100 trials per profile and algorithm. These correspond to 500 paired stochastic trials on a selected 15-customer instance.

## 11. Reproducibility and Research Limitations

The framework supports fixed seeds, shared initial solutions, paired stochastic scenarios, preserved configurations, source and instance hashes, checkpointing and solution re-evaluation. Re-evaluation uses the implemented model and is not an independent mathematical proof.

- The principal deterministic comparison uses small instances and selected medium-scale experiments. Comprehensive large-scale optimization comparisons were not completed.
- The main batch experiments use optimizer seed 0; dataset seed identifiers denote distinct generated instances rather than repeated optimizer seeds.
- The medium-scale comparison is incomplete, and stochastic results are limited to the selected instance and uncertainty profiles.
- Natural and equal-time results should be reported separately. Runtime measurements depend on the hardware and execution environment.
- The adopted configuration follows the reference repository settings, which differ in some respects from the published article. These differences should be documented in the academic report.
- Matching heuristic objective values do not establish global optimality. The evidence does not establish universal superiority of TS-ALNS.

## 12. Preliminary Algorithm Development

| Version | Main development |
|---|---|
| E0 | Baseline TS-ALNS |
| E1 | Variable removal count |
| E2 | Diversified repair |
| E3 | Adaptive operator selection |
| E4 | Hybrid repair |

E2 was selected following preliminary ablation and validation experiments and retained for the final experimental framework. E3 and E4 are development alternatives, not the selected final configuration.

## 13. Reference and Academic Purpose

This software was developed for an interdisciplinary academic project at Istinye University. It builds on the CTDPDRUCP research framework and its reference implementation, with the proposed TS-ALNS extension and associated experimental and application components.

Reference repository: https://github.com/liciaochao/CTDPDRUCP

The full bibliographic citation of the reference article and attribution of reused and newly developed components should be provided in the accompanying final academic report.

## V4 Performance Update

- Added optional fail-fast feasibility validation.
- Added early drone range and energy feasibility checks.
- Introduced vehicle-pair capacity caching.
- Reduced unnecessary deep-copy operations.
- Preserved mathematical constraints and algorithm parameters.
- Regression tests completed successfully.

### Performance Benchmark

150-customer instance, seed 0, Quick mode:

| Metric | Previous E2 | V4 |
|---|---:|---:|
| Optimization time (s) | 656.97 | 379.14 |
| Final objective value | 370.232319 | 370.232319 |

The observed runtime reduction is approximately 42.29%.
This comparison is not a controlled ablation study.

### Final Experimental Protocol

Final experiments use Natural mode without a runtime limit.
Equal Budget experiments are retained for archival purposes
but excluded from the final evaluation.
Historical experiment results retain their original code provenance.
