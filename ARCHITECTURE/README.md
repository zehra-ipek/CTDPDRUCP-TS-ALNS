# CTDPDRUCP architecture — E1 snapshot

Source: CTDPDRUCP_src_current.zip. Diagrams are static source-derived views, not runtime traces. E2/E3 are not implemented in this snapshot.

- TS uses a 15-minute relaxed time-violation ceiling; physical constraints remain hard. Global best is hard-feasible. The q range is an experimental E1 choice, not a paper requirement.
- Paired MC is a callable API, not a GUI or batch integration. Default 100 trials; profile seed is separate from MC seed. The two plan builders are supplied by the caller.
- Batch does not persist convergence history. Final visualization requires report input and skips unavailable data. Gurobi reference equivalence is not established.
- GUI progress is indeterminate; Stop is implemented but not yet runtime-tested in the conversation.
- Class diagram is a selected domain and optimizer view, not an exhaustive UML model. Mermaid rendering has not been executed here.

## 01_system_architecture

```mermaid
flowchart TD
 G[optimizer_gui] --> W[optimizer_worker]
 B[batch_runner] --> I[Config / Instance / DistanceMatrix]
 W --> I
 I --> E[EFPRC initial solution]
 E --> A[PureACO / PureALNS / ACOALNS / TSALNS]
 A --> V[ObjectiveCalculator and feasibility]
 V --> S[Validated solution]
 S --> B2[runs.csv and solution JSON]
 B2 --> R[central_report]
 R --> F[final_visualization]
 P[paired_mc / stochastic_experiments] --> M[monte_carlo]
 S -. supplied plan .-> M
 M --> O[OnlineSimulator]
 O --> L[FastALNS local recourse]
 O --> T[stochastic_metrics / stochastic_exporter]
 T -. optional inputs .-> R
```

## 02_class_diagram

```mermaid
classDiagram
 class Instance {
 +customer_count
 +get_customer(customer_id)
 }
 class Customer {
 +customer_id
 +home_probabilities
 +time_window
 +is_pickup()
 +is_delivery()
 }
 class Truck
 class Drone
 class Depot
 class Solution {
 +unserved_customers
 +get_served_customers()
 }
 class VehiclePair {
 +pair_id
 +truck_route
 +get_truck_customers()
 +get_drone_customers()
 }
 class Sortie {
 +launch_node
 +recovery_node
 +customers
 +get_route()
 }
 Instance *-- Customer
 Instance *-- Truck
 Instance *-- Drone
 Instance *-- Depot
 Solution *-- VehiclePair
 VehiclePair *-- Sortie
 TSALNS --> ALNS
 TSALNS --> TabuMemory
 TSALNS --> TabuNeighborhood
 TSALNS ..> VehiclePairElimination
 TSALNS --> ObjectiveCalculator
 ACOALNS --> ACO
 ACOALNS --> ALNS
 ACOALNS --> ObjectiveCalculator
 TSALNS ..> Solution
 ACOALNS ..> Solution
 OnlineSimulator ..> FastALNS
 OnlineSimulator --> ResidualRouteManager
 OnlineSimulator ..> ResidualFeasibilityEvaluator
 ScenarioSimulator --|> OnlineSimulator
```

## 03_ts_alns_flowchart

```mermaid
flowchart TD
 A[Initialize from EFPRC or supplied solution] --> B[Initial ALNS intensification]
 B --> C[VPE attempt]
 C --> D{Accepted VPE?}
 D -->|Yes| E[Immediate intensification; retain lower cost without increasing active pairs]
 D -->|No| F[Generate neighborhood]
 E --> F
 F --> G[Random D1-D4 and R1-R3; q 2-5 clipped to availability]
 G --> H[Destroy and repair; reject repeats]
 H --> I[Hierarchical feasibility and time penalty]
 I --> J[Periodic VPE and cross-cluster candidates when eligible]
 J --> K[Tabu selection and aspiration]
 K --> L[Update current if admissible]
 L --> M{Hard feasible improvement?}
 M -->|Yes| N[Update global best and intensify]
 M -->|No| O[Track stagnation]
 N --> P[Check kick and stopping rules]
 O --> P
 P --> Q{Stop?}
 Q -->|No| F
 Q -->|Yes| R[Return validated best and diagnostics]
```

## 04_aco_alns_flowchart

```mermaid
flowchart TD
 A[Initialize EFPRC or supplied solution] --> B[Initialize clusters and pheromones]
 B --> C[Construct ant solution]
 C --> D[Refine ant with ALNS]
 D --> E[Evaluate candidate]
 E --> F[Retain feasible best]
 F --> G{More ants?}
 G -->|Yes| C
 G -->|No| H[Update pheromones and convergence]
 H --> I{Stopping condition?}
 I -->|No| C
 I -->|Yes| J[Return global best]
```

## 05_online_recourse

```mermaid
flowchart TD
 A[OnlineSimulator initialize] --> B[Schedule and dispatch events]
 B --> C[Truck / drone service and recovery]
 C --> D{Reactive replan triggered?}
 D -->|No| G[Continue event queue]
 D -->|Yes| E[ResidualRouteValidator and ResidualFeasibilityEvaluator]
 E --> F[LocalDestroyRepair + FastALNS.optimize]
 F --> H{Success and improved?}
 H -->|Yes| I[Apply residual solution and update deferred customers]
 H -->|No| G
 I --> G
 G --> J{Events remain?}
 J -->|Yes| B
 J -->|No| K[Execution result and replan records]
```

## 06_monte_carlo

```mermaid
flowchart TD
 A[Instance and profile seed] --> B[generate_profile: eight CAP slots per customer]
 B --> C[Shared scenario; deterministic false]
 C --> D[Plan builder A]
 C --> E[Plan builder B]
 D --> F[run_trials reactive true]
 E --> G[run_trials reactive true]
 H[Same MC seed and trial index] --> F
 H --> G
 F --> I[ScenarioSimulator: customer-keyed uniform <= visit-slot probability]
 G --> I
 I --> J[Online execution and recourse]
 J --> K[Trial records]
 K --> L[Separate summaries for A and B]
```

## 07_experiment_pipeline

```mermaid
flowchart TD
 A[Instances / configs / seeds / algorithms] --> B[batch_runner]
 B --> C[Frozen EFPRC per instance and seed]
 C --> D[Run selected algorithms]
 D --> E[Validate and persist solutions / statistics]
 E --> F[runs.csv]
 F --> G[central_report.build]
 H[comparison_analysis.analyse] --> G
 I[gurobi_benchmark reference report] --> G
 G --> J[CSV and Excel report]
 J --> K[final_visualization.build]
 L[Optional stochastic / route / convergence / battery inputs] --> K
 K --> M[PNG / PDF and visualization manifest]
```

## 08_gui_architecture

```mermaid
flowchart TD
 A[App: Tkinter] --> B[Select instance / config / algorithm / seed / quick]
 B --> C[run_job: subprocess.Popen]
 C --> D[optimizer_worker.main]
 D --> E[EFPRC and selected optimizer]
 E --> F[Validate and save initial.json / solution.json / result.json]
 D --> G[stdout and stderr]
 G --> H[Reader thread and queue]
 H --> I[App.poll]
 F --> I
 I --> J[Metrics / log / route drawing]
 J --> K[Export CSV]
 A --> L[Stop: terminate subprocess]
```

