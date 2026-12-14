from time_budget import bounded_call
from progress import report_progress

import math
import time

from copy import deepcopy

from config import Config
from models import Instance, Solution
from distance import DistanceMatrix
from objective import ObjectiveCalculator
from efprc import EFPRC
from aco import ACO
from alns import ALNS


class ACOALNS:

    EPSILON = 1e-9

    def __init__(
        self,
        instance: Instance,
        config: Config,
        matrix: DistanceMatrix,
        seed=0
    ):

        self.instance = instance
        self.config = config
        self.matrix = matrix
        self.seed = seed

        self.objective = ObjectiveCalculator(
            instance, config, matrix
        )

        self.default_aco_iterations = int(
            config.get("aco", "max_iterations")
        )

        self.default_ant_count = int(
            config.get("aco", "ant_count")
        )

        self.default_alns_iterations = int(
            config.get("alns", "iterations")
        )

        self.validate_parameters(
            self.default_aco_iterations,
            self.default_ant_count,
            self.default_alns_iterations
        )

        self.reset()

    # ==============================================
    # 1. Parameter validation
    # ==============================================

    def validate_parameters(
        self,
        aco_iterations,
        ant_count,
        alns_iterations
    ):

        parameters = {
            "ACO iterations": aco_iterations,
            "Ant count": ant_count,
            "ALNS iterations": alns_iterations
        }

        for name, value in parameters.items():

            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or value <= 0
            ):

                raise ValueError(
                    f"Invalid {name}: {value}"
                )

    # ==============================================
    # 2. Reset optimizer
    # ==============================================

    def reset(self):

        self.aco = ACO(
            self.instance,
            self.config,
            self.matrix,
            seed=self.seed
        )

        self.efprc = EFPRC(
            self.instance,
            self.config,
            self.matrix,
            seed=self.seed
        )

        self.history = []

        self.ant_history = []

        self.best_history = []

        self.convergence_data = []

        self.statistics = {

            "constructed_ants": 0,

            "successful_ants": 0,

            "failed_ants": 0,

            "fallback_ants": 0,

            "refined_ants": 0,

            "improved_ants": 0,

            "global_improvements": 0,

            "total_alns_iterations": 0,

            "accepted_alns_moves": 0,

            "rejected_alns_moves": 0,

            "relaxed_alns_moves": 0,

            "pheromone_updates": 0,

            "pheromone_restarts": 0
        }

        self.timing = {

            "initialization_time": 0.0,

            "construction_time": 0.0,

            "alns_time": 0.0,

            "pheromone_time": 0.0,

            "total_time": 0.0
        }

    # ==============================================
    # 3. Strict solution evaluation
    # ==============================================

    def evaluate(self, solution):

        return self.objective.evaluate(
            solution,
            allow_unserved=False
        )

    # ==============================================
    # 4. Initial solution
    # ==============================================

    def initialize_solution(
        self,
        initial_solution=None
    ):

        start = time.perf_counter()

        if initial_solution is None:

            result = self.efprc.run()

            if not result["success"]:

                raise RuntimeError(
                    "EFPRC initialization failed"
                )

            solution = deepcopy(
                result["solution"]
            )

        else:

            solution = deepcopy(
                initial_solution
            )

        evaluation = self.evaluate(solution)

        if not evaluation["feasible"]:

            raise ValueError(
                "Initial solution is infeasible"
            )

        if solution.unserved_customers:

            raise ValueError(
                "Initial solution is incomplete"
            )

        self.timing["initialization_time"] = (
            time.perf_counter() - start
        )

        return {
            "solution": solution,
            "objective": evaluation,
            "cost": evaluation["z_total"]
        }

    # ==============================================
    # 5. Extract clusters from initial solution
    # ==============================================

    def get_initial_clusters(self, solution):

        clusters = {}

        for pair in solution.vehicle_pairs:

            customers = (
                pair.get_truck_customers()
                + pair.get_drone_customers()
            )

            clusters[pair.pair_id] = sorted(
                customers
            )

        expected_pairs = set(
            range(
                1,
                self.instance.vehicle_pair_count + 1
            )
        )

        for pair_id in expected_pairs:

            clusters.setdefault(pair_id, [])

        assigned = [
            customer_id
            for customers in clusters.values()
            for customer_id in customers
        ]

        expected_customers = {
            customer.customer_id
            for customer in self.instance.customers
        }

        if set(clusters) != expected_pairs:

            raise ValueError(
                "Invalid vehicle pair partition"
            )

        if (
            set(assigned) != expected_customers
            or len(assigned) != len(expected_customers)
        ):

            raise ValueError(
                "Invalid customer partition"
            )

        return clusters

    # ==============================================
    # 6. Construct an ant
    # ==============================================

    def construct_ant(self, clusters):

        start = time.perf_counter()

        result = self.aco.construct_ant(
            clusters
        )

        elapsed = time.perf_counter() - start

        self.timing["construction_time"] += (
            elapsed
        )

        self.statistics["constructed_ants"] += 1

        if result["fallback_used"]:

            self.statistics["fallback_ants"] += 1

        if result["success"]:

            self.statistics["successful_ants"] += 1

        else:

            self.statistics["failed_ants"] += 1

        return {
            **result,
            "construction_time": elapsed
        }

    # ==============================================
    # 7. Refine ant with ALNS
    # ==============================================

    def refine_ant(
        self,
        solution,
        alns_iterations,
        ant_seed,
        allow_relaxed=True,
        enable_cross_cluster=True,
        time_budget=None
    ):

        start = time.perf_counter()

        engine = ALNS(
            self.instance,
            self.config,
            self.matrix,
            seed=ant_seed
        )

        result = engine.run(

            initial_solution=solution,

            iterations=alns_iterations,

            allow_relaxed=allow_relaxed,

            enable_cross_cluster=enable_cross_cluster,

            verbose=False,

            time_budget=time_budget
        )

        elapsed = time.perf_counter() - start

        self.timing["alns_time"] += elapsed

        if not result["success"]:

            raise RuntimeError(
                "ALNS refinement failed"
            )

        evaluation = self.evaluate(
            result["best_solution"]
        )

        if not evaluation["feasible"]:

            raise RuntimeError(
                "ALNS returned an infeasible solution"
            )

        self.statistics["refined_ants"] += 1

        self.statistics["total_alns_iterations"] += (
            result["iterations"]
        )

        self.statistics["accepted_alns_moves"] += (
            result["statistics"]["accepted"]
        )

        self.statistics["rejected_alns_moves"] += (
            result["statistics"]["rejected"]
        )

        self.statistics["relaxed_alns_moves"] += (
            result["statistics"]["relaxed_accepted"]
        )

        return {
            "solution": result["best_solution"],
            "cost": evaluation["z_total"],
            "objective": evaluation,
            "alns_result": result,
            "refinement_time": elapsed
        }

    # ==============================================
    # 8. Record convergence
    # ==============================================

    def record_convergence(
        self,
        evaluation_index,
        aco_iteration,
        ant_index,
        alns_iteration,
        current_cost,
        best_cost
    ):

        self.convergence_data.append({

            "evaluation_index": evaluation_index,

            "aco_iteration": aco_iteration,

            "ant_index": ant_index,

            "alns_iteration": alns_iteration,

            "current_cost": current_cost,

            "best_cost": best_cost
        })

    # ==============================================
    # 9. Main ACO-ALNS optimization
    # ==============================================

    def run(
        self,
        initial_solution=None,
        aco_iterations=None,
        ant_count=None,
        alns_iterations=None,
        allow_relaxed=True,
        enable_cross_cluster=True,
        verbose=True,
        time_budget=None
    ):

        self.reset()

        if aco_iterations is None:

            aco_iterations = (
                self.default_aco_iterations
            )

        if ant_count is None:

            ant_count = self.default_ant_count

        if alns_iterations is None:

            alns_iterations = (
                self.default_alns_iterations
            )

        self.validate_parameters(
            aco_iterations,
            ant_count,
            alns_iterations
        )

        total_start = time.perf_counter()

        # ------------------------------------------
        # Initial feasible solution
        # ------------------------------------------

        initial = self.initialize_solution(
            initial_solution
        )

        initial_cost = initial["cost"]

        global_best = deepcopy(
            initial["solution"]
        )

        global_best_cost = initial_cost

        global_best_objective = (
            initial["objective"]
        )

        clusters = self.get_initial_clusters(
            initial["solution"]
        )

        self.best_history.append(
            global_best_cost
        )

        evaluation_index = 0

        convergence_best = global_best_cost

        self.record_convergence(

            evaluation_index=0,

            aco_iteration=0,

            ant_index=0,

            alns_iteration=0,

            current_cost=initial_cost,

            best_cost=global_best_cost
        )

        stop_reason = "maximum_iterations"

        if verbose:

            print("\n" + "=" * 65)

            print("ACO-ALNS OPTIMIZATION")

            print("=" * 65)

            print(
                f"Initial cost: {initial_cost:.6f}"
            )

            print("ACO iterations:", aco_iterations)

            print("Ant count:", ant_count)

            print("ALNS iterations:", alns_iterations)

        # ==========================================
        # ACO OUTER LOOP
        # ==========================================

        for outer_iteration in range(
                1,
                aco_iterations + 1
        ):

            if time_budget is not None and time_budget.expired():
                stop_reason = "time_budget"
                break

            iteration_start = time.perf_counter()

            iteration_start = time.perf_counter()

            previous_best_cost = global_best_cost

            iteration_best = None

            iteration_best_cost = math.inf

            iteration_best_objective = None

            successful_ants = 0

            if verbose:

                print(
                    f"\n--- ACO Iteration "
                    f"{outer_iteration}/{aco_iterations} ---"
                )

            # ======================================
            # ANT COLONY LOOP
            # ======================================

            for ant_index in range(
                    1,
                    ant_count + 1
            ):

                if time_budget is not None and time_budget.expired():
                    stop_reason = "time_budget"
                    break

                ant = bounded_call(time_budget, self.construct_ant, clusters)
                if ant is None:
                    stop_reason = "time_budget"
                    break

                if not ant["success"]:

                    self.ant_history.append({

                        "aco_iteration": outer_iteration,

                        "ant_index": ant_index,

                        "success": False,

                        "fallback_used": (
                            ant["fallback_used"]
                        )
                    })

                    if verbose:

                        print(
                            f"Ant {ant_index}: "
                            "construction failed"
                        )

                    if verbose:
                        report_progress("ACO-ALNS", (outer_iteration - 1) * ant_count + ant_index, aco_iterations * ant_count, total_start)
                    continue

                successful_ants += 1

                ant_initial_cost = ant["cost"]

                # Distinct reproducible seed per ant

                ant_seed = (

                    self.seed

                    + (outer_iteration - 1)
                    * ant_count

                    + ant_index
                )

                refined = self.refine_ant(

                    solution=ant["solution"],

                    alns_iterations=alns_iterations,

                    ant_seed=ant_seed,

                    allow_relaxed=allow_relaxed,

                    enable_cross_cluster=(
                        enable_cross_cluster
                    ),
                    time_budget=time_budget

                )

                refined_cost = refined["cost"]

                saving = (
                    ant_initial_cost - refined_cost
                )

                if saving > self.EPSILON:

                    self.statistics[
                        "improved_ants"
                    ] += 1

                if (
                    refined_cost
                    > ant_initial_cost + self.EPSILON
                ):

                    raise RuntimeError(
                        "ALNS best cost became worse"
                    )

                # ----------------------------------
                # Detailed ALNS convergence
                # ----------------------------------

                alns_result = refined["alns_result"]

                convergence_best = min(

                    convergence_best,

                    ant_initial_cost
                )
                if (
                        time_budget is not None
                        and len(alns_result["best_history"]) == 1
                ):
                    evaluation_index += 1

                    self.record_convergence(
                        evaluation_index=evaluation_index,
                        aco_iteration=outer_iteration,
                        ant_index=ant_index,
                        alns_iteration=0,
                        current_cost=ant_initial_cost,
                        best_cost=convergence_best
                    )

                for inner_iteration in range(
                    1,
                    len(alns_result["best_history"])
                ):

                    evaluation_index += 1

                    local_best = (
                        alns_result["best_history"]
                        [inner_iteration]
                    )

                    convergence_best = min(

                        convergence_best,

                        local_best
                    )

                    self.record_convergence(

                        evaluation_index=(
                            evaluation_index
                        ),

                        aco_iteration=outer_iteration,

                        ant_index=ant_index,

                        alns_iteration=inner_iteration,

                        current_cost=(
                            alns_result["current_history"]
                            [inner_iteration]
                        ),

                        best_cost=convergence_best
                    )

                # ----------------------------------
                # Update iteration best
                # ----------------------------------

                if (
                    refined_cost
                    < iteration_best_cost
                    - self.EPSILON
                ):

                    iteration_best = deepcopy(
                        refined["solution"]
                    )

                    iteration_best_cost = refined_cost

                    iteration_best_objective = (
                        refined["objective"]
                    )

                # ----------------------------------
                # Ant statistics
                # ----------------------------------

                self.ant_history.append({

                    "aco_iteration": outer_iteration,

                    "ant_index": ant_index,

                    "seed": ant_seed,

                    "success": True,

                    "fallback_used": (
                        ant["fallback_used"]
                    ),

                    "raw_cost": ant.get("raw_cost"),

                    "initial_cost": ant_initial_cost,

                    "refined_cost": refined_cost,

                    "saving": saving,

                    "construction_time": (
                        ant["construction_time"]
                    ),

                    "refinement_time": (
                        refined["refinement_time"]
                    ),

                    "alns_iterations": (
                        alns_result["iterations"]
                    )
                })

                if verbose:

                    print(

                        f"Ant {ant_index:2d} | "

                        f"Initial: {ant_initial_cost:.4f} | "

                        f"Refined: {refined_cost:.4f} | "

                        f"Saving: {saving:.4f} | "

                        f"Fallback: "
                        f"{ant['fallback_used']}"
                    )

                if verbose:
                    report_progress("ACO-ALNS", (outer_iteration - 1) * ant_count + ant_index, aco_iterations * ant_count, total_start)

            # ======================================
            # GLOBAL BEST UPDATE
            # ======================================

            improved = False

            if iteration_best is not None:

                if (
                    iteration_best_cost
                    < global_best_cost - self.EPSILON
                ):

                    global_best = deepcopy(
                        iteration_best
                    )

                    global_best_cost = (
                        iteration_best_cost
                    )

                    global_best_objective = (
                        iteration_best_objective
                    )

                    improved = True

                    self.statistics[
                        "global_improvements"
                    ] += 1
            if time_budget is not None and time_budget.expired():
                stop_reason = "time_budget"

                self.best_history.append(
                    global_best_cost
                )

                self.history.append({
                    "aco_iteration": outer_iteration,
                    "successful_ants": successful_ants,
                    "iteration_best_cost": iteration_best_cost,
                    "global_best_cost": global_best_cost,
                    "improved": improved,
                    "partial_iteration": True,
                    "iteration_time": (
                            time.perf_counter() - iteration_start
                    )
                })

                break

            # ======================================
            # PHEROMONE UPDATE
            # ======================================

            pheromone_start = time.perf_counter()

            pheromone_update = None

            if iteration_best is not None:

                pheromone_update = (
                    self.aco.update_pheromones(

                        iteration_best=iteration_best,

                        iteration_cost=iteration_best_cost,

                        global_best=global_best,

                        global_cost=global_best_cost
                    )
                )

                self.statistics[
                    "pheromone_updates"
                ] += 1

            else:

                # No feasible ant in this iteration

                self.aco.evaporate()

            # ======================================
            # STAGNATION MANAGEMENT
            # ======================================

            stagnation = self.aco.register_iteration(

                iteration_cost=iteration_best_cost,

                previous_best_cost=previous_best_cost
            )

            if stagnation["restarted"]:

                self.statistics[
                    "pheromone_restarts"
                ] += 1

            self.timing["pheromone_time"] += (

                time.perf_counter()
                - pheromone_start
            )

            self.best_history.append(
                global_best_cost
            )

            pheromone_summary = (
                self.aco.get_summary()
            )

            # ======================================
            # ITERATION HISTORY
            # ======================================

            event = {

                "aco_iteration": outer_iteration,

                "successful_ants": successful_ants,

                "iteration_best_cost": (
                    iteration_best_cost
                ),

                "global_best_cost": global_best_cost,

                "improved": improved,

                "stagnation_count": (
                    stagnation["stagnation_count"]
                ),

                "restarted": stagnation["restarted"],

                "pheromone_update": pheromone_update,

                "minimum_pheromone": (
                    pheromone_summary["minimum_pheromone"]
                ),

                "maximum_pheromone": (
                    pheromone_summary["maximum_pheromone"]
                ),

                "average_pheromone": (
                    pheromone_summary["average_pheromone"]
                ),

                "iteration_time": (
                    time.perf_counter()
                    - iteration_start
                )
            }

            self.history.append(event)

            if verbose:

                print(
                    f"Iteration best: "
                    f"{iteration_best_cost:.6f}"
                )

                print(
                    f"Global best: "
                    f"{global_best_cost:.6f}"
                )

                print(
                    "Stagnation:",
                    stagnation["stagnation_count"]
                )

            if stagnation["should_stop"]:

                stop_reason = "stagnation"

                break

        # ==========================================
        # FINAL VALIDATION
        # ==========================================

        final_evaluation = self.evaluate(
            global_best
        )

        if not final_evaluation["feasible"]:

            raise RuntimeError(
                "Final ACO-ALNS solution is infeasible"
            )

        if global_best.unserved_customers:

            raise RuntimeError(
                "Final solution is incomplete"
            )

        if abs(

            final_evaluation["z_total"]

            - global_best_cost

        ) > self.EPSILON:

            raise RuntimeError(
                "Final objective inconsistency"
            )

        self.timing["total_time"] = (

            time.perf_counter()
            - total_start
        )

        saving = initial_cost - global_best_cost

        improvement_percent = (

            100.0 * saving / initial_cost

            if initial_cost > 0

            else 0.0
        )

        return {

            "algorithm": "ACO-ALNS",

            "success": True,

            "feasible": True,

            "complete": True,

            "solution": global_best,

            "best_solution": global_best,

            "initial_solution": deepcopy(
                initial["solution"]
            ),

            "initial_objective": initial["objective"],

            "objective": final_evaluation,

            "initial_cost": initial_cost,

            "best_cost": global_best_cost,

            "final_cost": global_best_cost,

            "saving": saving,

            "improvement_percent": improvement_percent,

            "aco_iterations": len(self.history),

            "ant_count": ant_count,

            "alns_iterations_per_ant": alns_iterations,

            "stop_reason": stop_reason,

            "elapsed_time": self.timing["total_time"],

            "statistics": dict(self.statistics),

            "timing": dict(self.timing),

            "history": deepcopy(self.history),

            "ant_history": deepcopy(self.ant_history),

            "best_history": list(self.best_history),

            "convergence_data": deepcopy(
                self.convergence_data
            ),

            "pheromone_statistics": (
                self.aco.get_summary()
            ),

            "initial_clusters": deepcopy(clusters)
        }

    # ==============================================
    # 10. Print final optimization report
    # ==============================================

    def print_report(self, result):

        print("\n" + "=" * 65)

        print("ACO-ALNS FINAL OPTIMIZATION REPORT")

        print("=" * 65)

        print("Success:", result["success"])

        print("Feasible:", result["feasible"])

        print("Complete:", result["complete"])

        print(
            "Initial cost:",
            round(result["initial_cost"], 6)
        )

        print(
            "Final cost:",
            round(result["final_cost"], 6)
        )

        print(
            "Total saving:",
            round(result["saving"], 6)
        )

        print(
            "Improvement:",
            f"{result['improvement_percent']:.2f}%"
        )

        print(
            "ACO iterations:",
            result["aco_iterations"]
        )

        print(
            "Stop reason:",
            result["stop_reason"]
        )

        print("\nCOST BREAKDOWN")

        objective = result["objective"]

        for name in (

            "z_fixed",

            "z_truck",

            "z_drone",

            "z_fail_expected",

            "z_tw_penalty",

            "z_unserved_penalty",

            "z_total"
        ):

            print(
                name,
                ":",
                round(objective[name], 6)
            )

        print("\nALGORITHM STATISTICS")

        for name, value in (
            result["statistics"].items()
        ):

            print(name, ":", value)

        print("\nTIMING REPORT")

        for name, value in result["timing"].items():

            print(
                name,
                ":",
                round(value, 4),
                "seconds"
            )

        print("\nBEST SOLUTION ROUTES")

        for pair in (
            result["best_solution"].vehicle_pairs
        ):

            print("\nVehicle pair:", pair.pair_id)

            print("Truck route:", pair.truck_route)

            for sortie in pair.sorties:

                print(
                    "Drone sortie:",
                    sortie.get_route()
                )

        print("\nPERFORMANCE INDICATORS")

        print(
            "Total truck distance:",
            round(
                objective["total_truck_distance"],
                6
            ),
            "km"
        )

        print(
            "Total drone energy:",
            round(
                objective["total_drone_energy"],
                6
            ),
            "Wh"
        )

        print(
            "Makespan:",
            round(objective["makespan"], 6),
            "minutes"
        )

        print(
            "Expected failures:",
            round(
                objective["expected_failures"],
                6
            )
        )

        print("=" * 65)


# ==================================================
# INTEGRATION TESTS
# ==================================================

if __name__ == "__main__":

    from pathlib import Path
    from dataclasses import replace

    from data_loader import (
        load_instance,
        load_solution
    )

    ROOT = Path(__file__).resolve().parent.parent

    experiment = (

        ROOT

        / "DATA"

        / "Parameter Settings"

        / "S_N100"
    )

    instance = load_instance(
        experiment / "instance_used.json"
    )

    config = Config(
        experiment / "config_used.json"
    )

    matrix = DistanceMatrix(instance)

    reference = load_solution(
        experiment / "solution_detail.json"
    )

    original = deepcopy(reference)

    optimizer = ACOALNS(

        instance,

        config,

        matrix,

        seed=0
    )

    # TEST 1: Default parameters

    print("\n--- Default Parameters Test ---")

    assert optimizer.default_aco_iterations == 5

    assert optimizer.default_ant_count == 5

    assert optimizer.default_alns_iterations == 100

    print("Default parameters passed!")

    # TEST 2: Initial solution

    print("\n--- Initial Solution Test ---")

    initial = optimizer.initialize_solution()

    assert initial["objective"]["feasible"]

    assert not initial["solution"].unserved_customers

    print("Initial cost:", initial["cost"])

    print("Initial solution passed!")

    # TEST 3: Customer clusters

    print("\n--- Initial Clusters Test ---")

    clusters = optimizer.get_initial_clusters(
        initial["solution"]
    )

    assert set(clusters) == {1}

    assert set(clusters[1]) == set(range(1, 16))

    assert len(clusters[1]) == 15

    print("Initial clusters passed!")

    # TEST 4: Ant construction

    print("\n--- Ant Construction Test ---")

    ant = optimizer.construct_ant(clusters)

    assert ant["success"]

    assert ant["objective"]["feasible"]

    print("Ant construction passed!")

    # TEST 5: ALNS refinement

    print("\n--- Ant Refinement Test ---")

    refined = optimizer.refine_ant(

        solution=ant["solution"],

        alns_iterations=3,

        ant_seed=1
    )

    assert refined["objective"]["feasible"]

    assert refined["cost"] <= ant["cost"] + 1e-9

    print("Ant refinement passed!")

    # TEST 6: Complete hybrid optimization

    print("\n--- Hybrid Optimization Test ---")

    result = optimizer.run(

        initial_solution=initial["solution"],

        aco_iterations=2,

        ant_count=2,

        alns_iterations=5,

        verbose=True
    )

    assert result["success"]

    assert result["feasible"]

    assert result["complete"]

    assert result["algorithm"] == "ACO-ALNS"

    optimizer.print_report(result)

    print("Hybrid optimization passed!")

    # TEST 7: Global best preservation

    print("\n--- Global Best Test ---")

    assert result["best_cost"] <= (

        result["initial_cost"] + 1e-9
    )

    assert result["saving"] >= -1e-9

    print("Global best preservation passed!")

    # TEST 8: ACO iteration accounting

    print("\n--- ACO Iteration Test ---")

    assert result["aco_iterations"] == 2

    assert len(result["history"]) == 2

    assert len(result["best_history"]) == 3

    print("ACO iteration accounting passed!")

    # TEST 9: Ant accounting

    print("\n--- Ant Accounting Test ---")

    stats = result["statistics"]

    assert stats["constructed_ants"] == 4

    assert stats["successful_ants"] == 4

    assert stats["refined_ants"] == 4

    assert stats["failed_ants"] == 0

    assert len(result["ant_history"]) == 4

    print("Ant accounting passed!")

    # TEST 10: ALNS iteration accounting

    print("\n--- ALNS Iteration Accounting Test ---")

    assert stats["total_alns_iterations"] == 20

    assert (

        stats["accepted_alns_moves"]

        + stats["rejected_alns_moves"]

        == 20
    )

    print("ALNS iteration accounting passed!")

    # TEST 11: Pheromone update accounting

    print("\n--- Pheromone Update Test ---")

    assert stats["pheromone_updates"] == 2

    assert all(

        optimizer.aco.tau_min

        <= value

        <= optimizer.aco.tau_max

        for value in optimizer.aco.pheromones.values()
    )

    print("Pheromone update passed!")

    # TEST 12: Outer convergence

    print("\n--- Outer Convergence Test ---")

    history = result["best_history"]

    assert all(

        history[i + 1] <= history[i] + 1e-9

        for i in range(len(history) - 1)
    )

    print("Outer convergence passed!")

    # TEST 13: Detailed convergence

    print("\n--- Detailed Convergence Test ---")

    convergence = result["convergence_data"]

    assert len(convergence) == 21

    assert convergence[0]["evaluation_index"] == 0

    assert convergence[-1]["evaluation_index"] == 20

    assert all(

        convergence[i + 1]["best_cost"]

        <= convergence[i]["best_cost"] + 1e-9

        for i in range(len(convergence) - 1)
    )

    assert abs(

        convergence[-1]["best_cost"]

        - result["best_cost"]

    ) < 1e-9

    print("Detailed convergence passed!")

    # TEST 14: Customer conservation

    print("\n--- Customer Conservation Test ---")

    served = (

        result["best_solution"]

        .get_served_customers()
    )

    assert len(served) == 15

    assert set(served) == set(range(1, 16))

    assert not result[
        "best_solution"
    ].unserved_customers

    print("Customer conservation passed!")

    # TEST 15: Final feasibility

    print("\n--- Final Feasibility Test ---")

    final = optimizer.evaluate(
        result["best_solution"]
    )

    assert final["feasible"]

    assert final["complete"]

    assert final["feasibility"]["violation_count"] == 0

    print("Final feasibility passed!")

    # TEST 16: Objective consistency

    print("\n--- Objective Consistency Test ---")

    assert abs(

        final["z_total"]

        - result["best_cost"]

    ) < 1e-9

    component_sum = (

        final["z_fixed"]

        + final["z_truck"]

        + final["z_drone"]

        + final["z_fail_expected"]

        + final["z_tw_penalty"]

        + final["z_unserved_penalty"]
    )

    assert abs(

        component_sum - final["z_total"]

    ) < 1e-9

    print("Objective consistency passed!")

    # TEST 17: Timing report

    print("\n--- Timing Report Test ---")

    assert all(

        value >= 0

        for value in result["timing"].values()
    )

    assert result["elapsed_time"] > 0

    print("Timing report passed!")

    # TEST 18: Reproducibility

    print("\n--- Reproducibility Test ---")

    first = optimizer.run(

        initial_solution=reference,

        aco_iterations=1,

        ant_count=2,

        alns_iterations=3,

        verbose=False
    )

    second = optimizer.run(

        initial_solution=reference,

        aco_iterations=1,

        ant_count=2,

        alns_iterations=3,

        verbose=False
    )

    assert first["best_solution"] == (

        second["best_solution"]
    )

    assert first["best_history"] == (

        second["best_history"]
    )

    assert first["convergence_data"] == (

        second["convergence_data"]
    )

    print("Reproducibility passed!")

    # TEST 19: Stochastic optimization

    print("\n--- Stochastic Optimization Test ---")

    stochastic_config = deepcopy(config)

    stochastic_config.data["deterministic"] = False

    stochastic_instance = replace(

        instance,

        customers=tuple(

            replace(

                customer,

                home_probabilities=(

                    0.35, 0.50, 0.95, 0.85,

                    0.70, 0.60, 0.55, 0.45
                )
            )

            for customer in instance.customers
        )
    )

    stochastic_optimizer = ACOALNS(

        stochastic_instance,

        stochastic_config,

        DistanceMatrix(stochastic_instance),

        seed=0
    )

    stochastic_result = stochastic_optimizer.run(

        initial_solution=reference,

        aco_iterations=1,

        ant_count=2,

        alns_iterations=3,

        verbose=False
    )

    assert stochastic_result["success"]

    assert stochastic_result["objective"][
        "z_fail_expected"
    ] > 0

    assert stochastic_result["best_cost"] <= (

        stochastic_result["initial_cost"] + 1e-9
    )

    print("Stochastic optimization passed!")

    # TEST 20: Early stopping

    print("\n--- Early Stopping Test ---")

    early_config = deepcopy(config)

    early_config.data["aco"][
        "no_improve_max"
    ] = 1

    early_optimizer = ACOALNS(

        instance,

        early_config,

        matrix,

        seed=0
    )

    # Use an unchanged reference ant to isolate
    # the stagnation mechanism.

    reference_eval = early_optimizer.evaluate(
        reference
    )

    def unchanged_ant(clusters):

        return {

            "success": True,

            "solution": deepcopy(reference),

            "cost": reference_eval["z_total"],

            "raw_cost": reference_eval["z_total"],

            "fallback_used": False,

            "construction_time": 0.0
        }

    def unchanged_refinement(
        solution,
        alns_iterations,
        ant_seed,
        allow_relaxed=True,
        enable_cross_cluster=True
    ):

        cost = reference_eval["z_total"]

        return {

            "solution": deepcopy(solution),

            "cost": cost,

            "objective": reference_eval,

            "refinement_time": 0.0,

            "alns_result": {

                "iterations": alns_iterations,

                "best_history": (
                    [cost] * (alns_iterations + 1)
                ),

                "current_history": (
                    [cost] * (alns_iterations + 1)
                )
            }
        }

    early_optimizer.construct_ant = unchanged_ant

    early_optimizer.refine_ant = unchanged_refinement

    early_result = early_optimizer.run(

        initial_solution=reference,

        aco_iterations=5,

        ant_count=1,

        alns_iterations=1,

        verbose=False
    )

    assert early_result["aco_iterations"] == 1

    assert early_result["stop_reason"] == "stagnation"

    print("Early stopping passed!")

    # TEST 21: Multiple vehicle pairs

    print("\n--- Multi-Vehicle Test ---")

    multi_instance = replace(

        instance,

        vehicle_pair_count=3,

        trucks=tuple(

            replace(
                instance.trucks[0],
                truck_id=i
            )

            for i in range(1, 4)
        ),

        drones=tuple(

            replace(
                instance.drones[0],
                drone_id=i
            )

            for i in range(1, 4)
        )
    )

    multi_config = deepcopy(config)

    multi_config.data["etprc"]["k_cluster"] = 3

    multi_optimizer = ACOALNS(

        multi_instance,

        multi_config,

        DistanceMatrix(multi_instance),

        seed=0
    )

    multi_result = multi_optimizer.run(

        aco_iterations=1,

        ant_count=2,

        alns_iterations=3,

        verbose=False
    )

    assert multi_result["success"]

    assert multi_result["feasible"]

    assert len(

        multi_result["best_solution"].vehicle_pairs

    ) == 3

    assert len(

        multi_result["best_solution"]

        .get_served_customers()

    ) == 15

    print("Multi-vehicle optimization passed!")

    # TEST 22: Invalid parameters

    print("\n--- Invalid Parameters Test ---")

    for parameters in (

        (0, 2, 3),

        (1, 0, 3),

        (1, 2, 0),

        (-1, 2, 3)
    ):

        try:

            optimizer.validate_parameters(
                *parameters
            )

            raise AssertionError(
                "Invalid parameters accepted"
            )

        except ValueError:

            pass

    print("Invalid parameters passed!")

    # TEST 23: Invalid initial solution

    print("\n--- Invalid Initial Solution Test ---")

    invalid_solution = deepcopy(reference)

    invalid_solution.unserved_customers.append(1)

    try:

        optimizer.initialize_solution(
            invalid_solution
        )

        raise AssertionError(
            "Invalid initial solution accepted"
        )

    except ValueError:

        pass

    print("Invalid initial solution passed!")

    # TEST 24: Original solution unchanged

    print("\n--- Original Solution Test ---")

    assert reference == original

    print("Original solution unchanged!")

    # TEST 25: Reset

    print("\n--- Reset Test ---")

    optimizer.reset()

    assert optimizer.history == []

    assert optimizer.ant_history == []

    assert optimizer.best_history == []

    assert optimizer.convergence_data == []

    assert all(

        value == 0

        for value in optimizer.statistics.values()
    )

    assert optimizer.aco.iteration == 0

    print("Reset passed!")

    print("\nALL ACO-ALNS INTEGRATION TESTS PASSED!")
