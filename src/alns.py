from time_budget import bounded_call

import math
import random
import time

from copy import deepcopy

from config import Config
from models import Instance, Solution
from distance import DistanceMatrix
from efprc import EFPRC
from destroy_operators import DestroyOperators
from repair_operators import RepairOperators
from cross_cluster import CrossClusterOperators
from adaptive_weights import AdaptiveOperatorWeights
from simulated_annealing import SimulatedAnnealing
from hierarchical_feasibility import HierarchicalFeasibility


# ==================================================
# RELAXED EVALUATION ADAPTER
# ==================================================

class RelaxedEvaluationAdapter:

    def __init__(self, hierarchy):

        self.hierarchy = hierarchy

        self.validator = hierarchy.validator

    def evaluate(
        self,
        solution,
        allow_unserved=True,
        fail_fast=False
    ):

        hierarchy = self.hierarchy

        validation = self.validator.validate_solution(
            solution,
            allow_unserved=allow_unserved,
            fail_fast=fail_fast
        )

        physical = hierarchy.check_physical(
            validation
        )

        if not physical["feasible"]:

            return {
                "feasible": False,
                "hard_feasible": False,
                "z_total": math.inf,
                "z_unserved_penalty": 0.0,
                "feasibility": validation
            }

        base = hierarchy.calculate_base_cost(
            solution,
            validation
        )

        violation = hierarchy.calculate_time_violation(
            validation
        )

        penalty = hierarchy.calculate_penalty(
            violation
        )

        unserved_penalty = (
            1000.0 * len(solution.unserved_customers)
        )

        return {

            **base,

            "feasible": True,

            "hard_feasible": (
                validation["feasible"]
                and not solution.unserved_customers
            ),

            "complete": not solution.unserved_customers,

            "z_total": (
                base["z_base"]
                + penalty
                + unserved_penalty
            ),

            "z_tw_penalty": penalty,

            "z_unserved_penalty": unserved_penalty,

            "time_violation": violation,

            "feasibility": validation
        }

    def get_presence_probability(
        self,
        customer_id,
        arrival_time
    ):

        return self.hierarchy.get_relaxed_probability(
            customer_id,
            arrival_time
        )


# ==================================================
# ALNS MAIN ENGINE
# ==================================================

class ALNS:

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

        self.default_iterations = int(
            config.get("alns", "iterations")
        )

        self.remove_min = int(
            config.get("alns", "remove_count_min")
        )

        self.remove_max = int(
            config.get("alns", "remove_count_max")
        )

        if self.default_iterations <= 0:

            raise ValueError(
                "Invalid iteration count"
            )

        if not (
            1 <= self.remove_min <= self.remove_max
        ):

            raise ValueError(
                "Invalid removal bounds"
            )

        self.reset()

    # 1. Initialize all components

    def reset(self):

        self.random = random.Random(self.seed)

        self.efprc = EFPRC(
            self.instance,
            self.config,
            self.matrix,
            seed=self.seed
        )

        self.destroy = DestroyOperators(
            self.instance,
            self.config,
            self.matrix,
            seed=self.seed
        )

        self.repair = RepairOperators(
            self.instance,
            self.config,
            self.matrix,
            seed=self.seed + 1
        )

        self.cross_cluster = CrossClusterOperators(
            self.instance,
            self.config,
            self.matrix,
            seed=self.seed + 2
        )

        self.weights = AdaptiveOperatorWeights(
            self.config,
            seed=self.seed + 3
        )

        self.sa = SimulatedAnnealing(
            self.config,
            seed=self.seed + 4
        )

        self.hierarchy = HierarchicalFeasibility(
            self.instance,
            self.config,
            self.matrix
        )

        self.relaxed_adapter = RelaxedEvaluationAdapter(
            self.hierarchy
        )
        self.strict_destroy_objective = self.destroy.objective

        self.strict_repair_objective = self.repair.objective

        self.allow_relaxed = False

        self.history = []

        self.best_history = []

        self.current_history = []

        self.statistics = {

            "accepted": 0,

            "rejected": 0,

            "global_improvements": 0,

            "relaxed_accepted": 0,

            "failed_repairs": 0,

            "cross_cluster_attempts": 0,

            "cross_cluster_accepted": 0
        }

    # 2. Configure search mode

    def configure_mode(self, allow_relaxed):

        self.allow_relaxed = bool(allow_relaxed)

        if self.allow_relaxed:

            self.destroy.objective = (
                self.relaxed_adapter
            )

            self.repair.objective = (
                self.relaxed_adapter
            )

        else:

            self.destroy.objective = (
                self.strict_destroy_objective
            )

            self.repair.objective = (
                self.strict_repair_objective
            )

    # 3. Generate removal count

    def get_removal_count(self, solution):

        available = len(
            self.destroy.get_removable_customers(
                solution
            )
        )

        if available == 0:

            return 0

        lower = min(
            self.remove_min,
            available
        )

        upper = min(
            self.remove_max,
            available
        )

        return self.random.randint(
            lower,
            upper
        )

    # 4. Obtain initial solution

    def initialize_solution(
        self,
        initial_solution=None
    ):

        if initial_solution is None:

            result = self.efprc.run()

            if not result["success"]:

                raise ValueError(
                    "EFPRC could not construct "
                    "a feasible initial solution"
                )

            solution = result["solution"]

        else:

            solution = deepcopy(
                initial_solution
            )

        evaluation = self.hierarchy.evaluate(
            solution
        )

        if not evaluation["hard_feasible"]:

            raise ValueError(
                "Initial solution must be hard feasible"
            )

        return solution, evaluation

    # 5. Destroy and repair

    def generate_candidate(
            self,
            solution,
            destroy_operator,
            repair_operator,
            q,
            allow_relaxed,
            diversified_repair=False,
            hybrid_repair=False,
            stagnation=0
    ):

        # Save previous configuration

        previous_search_mode = self.allow_relaxed

        previous_mode = self.repair.diversified_repair
        previous_hybrid = self.repair.hybrid_repair
        previous_probability = self.repair.greedy_probability

        try:

            # Configure requested feasibility mode

            self.configure_mode(allow_relaxed)

            self.repair.diversified_repair = diversified_repair
            self.repair.hybrid_repair = hybrid_repair

            if hybrid_repair:
                self.repair.update_hybrid_probability(
                    stagnation
                )

            # Destroy

            destroyed = self.destroy.destroy(
                solution,
                operator=destroy_operator,
                q=q
            )

            if not destroyed["structural_feasible"]:
                return {
                    "success": False,
                    "solution": destroyed["solution"],
                    "destroy": destroyed,
                    "repair": None
                }

            if destroyed["removed_count"] == 0:
                return {
                    "success": False,
                    "solution": destroyed["solution"],
                    "destroy": destroyed,
                    "repair": None
                }

            # Repair

            repaired = self.repair.repair(
                destroyed["solution"],
                operator=repair_operator,
                use_fallback=True
            )

            candidate = repaired["solution"]

            success = not candidate.unserved_customers

            if not allow_relaxed:
                success = (
                        success
                        and repaired["success"]
                )

            return {
                "success": success,
                "solution": candidate,
                "destroy": destroyed,
                "repair": repaired
            }

        finally:

            # Restore previous repair configuration

            self.repair.diversified_repair = previous_mode
            self.repair.hybrid_repair = previous_hybrid
            self.repair.greedy_probability = previous_probability

            # Restore previous feasibility mode

            self.configure_mode(previous_search_mode)

    # 6. Main optimization

    def run(
        self,
        initial_solution=None,
        iterations=None,
        allow_relaxed=True,
        enable_cross_cluster=True,
        verbose=True,
        time_budget=None
    ):

        self.reset()

        self.configure_mode(
            allow_relaxed
        )

        if iterations is None:

            iterations = self.default_iterations

        if (
            not isinstance(iterations, int)
            or iterations <= 0
        ):

            raise ValueError(
                "Invalid iteration count"
            )

        start_time = time.perf_counter()

        current_solution, current_eval = (
            self.initialize_solution(
                initial_solution
            )
        )

        best_solution = deepcopy(
            current_solution
        )

        best_eval = current_eval

        initial_cost = current_eval["z_hard"]

        best_cost = initial_cost

        self.best_history.append(
            best_cost
        )

        self.current_history.append(
            initial_cost
        )

        initial_solution_copy = deepcopy(
            current_solution
        )

        # ==========================================
        # ITERATION LOOP
        # ==========================================

        stop_reason = "max_iterations"

        for iteration in range(
                1,
                iterations + 1
        ):

            if time_budget is not None and time_budget.expired():
                stop_reason = "time_budget"
                break

            iteration_start = time.perf_counter()
            selected = self.weights.select_operators()

            destroy_operator = selected["destroy"]

            repair_operator = selected["repair"]

            q = self.get_removal_count(
                current_solution
            )

            # Both costs must use the same beta

            old_current_cost = (
                self.hierarchy.reprice(
                    current_eval
                )
            )

            old_best_cost = best_cost

            candidate_result = bounded_call(time_budget, self.generate_candidate,

                current_solution,

                destroy_operator,

                repair_operator,

                q,

                allow_relaxed
            )

            if candidate_result is None:
                stop_reason = "time_budget"
                break

            candidate_solution = (
                candidate_result["solution"]
            )

            candidate_eval = self.hierarchy.evaluate(
                candidate_solution
            )

            if not candidate_result["success"]:

                self.statistics[
                    "failed_repairs"
                ] += 1

            eligible = (

                candidate_result["success"]

                and candidate_eval["relaxed_feasible"]
            )

            if not allow_relaxed:

                eligible = (

                    eligible

                    and candidate_eval["hard_feasible"]
                )

            candidate_cost = (

                self.hierarchy.reprice(
                    candidate_eval
                )

                if eligible

                else math.inf
            )

            # Simulated Annealing decision

            decision = self.sa.step(

                current_cost=old_current_cost,

                candidate_cost=candidate_cost,

                feasible=eligible
            )

            accepted = decision["accepted"]

            global_improvement = False

            # Adaptive reward before changing incumbent

            reward = self.weights.record_result(

                destroy_operator=destroy_operator,

                repair_operator=repair_operator,

                candidate_cost=candidate_cost,

                current_cost=old_current_cost,

                best_cost=old_best_cost,

                accepted=accepted,

                feasible=eligible,

                hard_feasible=(
                    candidate_eval["hard_feasible"]
                )
            )

            # Update current solution

            if accepted:

                current_solution = deepcopy(
                    candidate_solution
                )

                current_eval = candidate_eval

                self.statistics["accepted"] += 1

                if not candidate_eval["hard_feasible"]:

                    self.statistics[
                        "relaxed_accepted"
                    ] += 1

            else:

                self.statistics["rejected"] += 1

            # Preserve best hard-feasible solution

            if (
                eligible
                and self.hierarchy.can_update_global_best(
                    candidate_eval,
                    best_cost
                )
            ):

                best_solution = deepcopy(
                    candidate_solution
                )

                best_eval = candidate_eval

                best_cost = candidate_eval["z_hard"]

                global_improvement = True

                self.statistics[
                    "global_improvements"
                ] += 1

            # Update penalty coefficient

            beta_event = self.hierarchy.update_beta(

                candidate_eval,

                accepted
            )

            # ======================================
            # CROSS-CLUSTER PERTURBATION
            # ======================================

            cross_result = None

            if (
                    enable_cross_cluster
                    and (
                    time_budget is None
                    or not time_budget.expired()
            )
                    and self.instance.vehicle_pair_count > 1

                and current_eval["hard_feasible"]

                and self.cross_cluster.should_apply(
                    iteration
                )
            ):

                self.statistics[
                    "cross_cluster_attempts"
                ] += 1

                cross_result = (
                    bounded_call(time_budget, self.cross_cluster.perturb,

                        current_solution,

                        iteration, cancelled={"accepted": False}
                    )
                )

                if cross_result["accepted"]:

                    cross_eval = self.hierarchy.evaluate(
                        cross_result["solution"]
                    )

                    if (

                        cross_eval["hard_feasible"]

                        and cross_eval["z_hard"]
                        < current_eval["z_hard"]
                        - self.EPSILON
                    ):

                        current_solution = deepcopy(
                            cross_result["solution"]
                        )

                        current_eval = cross_eval

                        self.statistics[
                            "cross_cluster_accepted"
                        ] += 1

                        if (
                            self.hierarchy
                            .can_update_global_best(
                                cross_eval,
                                best_cost
                            )
                        ):

                            best_solution = deepcopy(
                                current_solution
                            )

                            best_eval = cross_eval

                            best_cost = (
                                cross_eval["z_hard"]
                            )

                            global_improvement = True

                            self.statistics[
                                "global_improvements"
                            ] += 1

            # Reprice after beta update

            current_cost = self.hierarchy.reprice(
                current_eval
            )

            self.best_history.append(
                best_cost
            )

            self.current_history.append(
                current_cost
            )

            repair_result = candidate_result["repair"]

            event = {

                "iteration": iteration,

                "destroy_operator": destroy_operator,

                "repair_operator": repair_operator,

                "requested_removal_count": q,

                "removed_count": (
                    candidate_result["destroy"]
                    ["removed_count"]
                ),

                "repair_success": (
                    candidate_result["success"]
                ),

                "candidate_cost": candidate_cost,

                "previous_current_cost": (
                    old_current_cost
                ),

                "current_cost": current_cost,

                "best_cost": best_cost,

                "accepted": accepted,

                "hard_feasible": (
                    candidate_eval["hard_feasible"]
                ),

                "current_hard_feasible": (
                    current_eval["hard_feasible"]
                ),

                "time_violation": (
                    candidate_eval["time_violation"]
                ),

                "global_improvement": (
                    global_improvement
                ),

                "reward": reward["reward"],

                "outcome": reward["outcome"],

                "temperature": self.sa.temperature,

                "beta": self.hierarchy.beta,

                "beta_increased": (
                    beta_event["increased"]
                ),

                "destroy_evaluations": (
                    candidate_result["destroy"]
                    ["evaluation_count"]
                ),

                "repair_evaluations": (

                    repair_result["evaluation_count"]

                    if repair_result is not None

                    else 0
                ),

                "cross_cluster_triggered": (
                    cross_result is not None
                ),

                "cross_cluster_accepted": (

                    cross_result["accepted"]

                    if cross_result is not None

                    else False
                ),

                "iteration_time": (
                    time.perf_counter()
                    - iteration_start
                )
            }

            self.history.append(event)

            if verbose:

                print(

                    f"Iteration {iteration:4d} | "

                    f"{destroy_operator}-{repair_operator} | "

                    f"Current: {current_cost:.4f} | "

                    f"Best: {best_cost:.4f} | "

                    f"T: {self.sa.temperature:.4f} | "

                    f"Beta: {self.hierarchy.beta:.2f} | "

                    f"{reward['outcome']}"
                )

        # ==========================================
        # FINAL VALIDATION
        # ==========================================

        final_eval = self.hierarchy.evaluate(
            best_solution
        )

        if not final_eval["hard_feasible"]:

            raise RuntimeError(
                "Final best solution is infeasible"
            )

        elapsed_time = (
            time.perf_counter() - start_time
        )

        saving = initial_cost - best_cost

        improvement_percent = (

            100.0 * saving / initial_cost

            if initial_cost > 0

            else 0.0
        )

        return {

            "success": True,

            "feasible": True,

            "complete": (
                not best_solution.unserved_customers
            ),

            "solution": best_solution,

            "best_solution": best_solution,

            "current_solution": current_solution,

            "initial_solution": initial_solution_copy,

            "initial_cost": initial_cost,

            "best_cost": best_cost,

            "final_cost": best_cost,

            "current_cost": self.hierarchy.reprice(
                current_eval
            ),

            "saving": saving,

            "improvement_percent": (
                improvement_percent
            ),

            "iterations": len(self.history),
            "planned_iterations": iterations,

            "stop_reason": stop_reason,

            "elapsed_time": elapsed_time,

            "objective": final_eval,

            "history": deepcopy(self.history),

            "best_history": list(self.best_history),

            "current_history": list(
                self.current_history
            ),

            "statistics": dict(self.statistics),

            "operator_statistics": (
                self.weights.get_summary()
            ),

            "sa_statistics": self.sa.get_summary(),

            "penalty_statistics": (
                self.hierarchy.get_summary()
            ),

            "allow_relaxed": allow_relaxed
        }

    # 7. Print final report

    def print_report(self, result):

        print("\n" + "=" * 65)

        print("ALNS OPTIMIZATION REPORT")

        print("=" * 65)

        print("Success:", result["success"])

        print("Feasible:", result["feasible"])

        print("Complete:", result["complete"])

        print(
            "Initial cost:",
            round(result["initial_cost"], 6)
        )

        print(
            "Best cost:",
            round(result["best_cost"], 6)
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
            "Iterations:",
            result["iterations"]
        )

        print(
            "Elapsed time:",
            round(result["elapsed_time"], 4),
            "seconds"
        )

        for name, value in (
            result["statistics"].items()
        ):

            print(
                name.replace("_", " ").title(),
                ":",
                value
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

        self.weights.print_report()

        self.sa.print_report()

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

    # Generate a valid reference solution
    # using the current feasibility rules.

    reference_result = EFPRC(
        instance,
        config,
        matrix,
        seed=0
    ).run()

    assert reference_result["success"], (
        "EFPRC could not generate a valid test solution"
    )

    reference_solution = reference_result["solution"]

    original = deepcopy(reference_solution)

    engine = ALNS(

        instance,

        config,

        matrix,

        seed=0
    )

    # TEST 1: Initialization

    print("\n--- Initialization Test ---")

    solution, evaluation = (
        engine.initialize_solution(
            reference_solution
        )
    )

    assert evaluation["hard_feasible"]

    assert solution == reference_solution

    assert solution is not reference_solution

    print("Initialization passed!")

    # TEST 2: Removal bounds

    print("\n--- Removal Count Test ---")

    for _ in range(100):

        q = engine.get_removal_count(
            reference_solution
        )

        assert q == 3

    print("Removal count passed!")

    # TEST 3: Relaxed adapter

    print("\n--- Relaxed Adapter Test ---")

    adapter_result = (
        engine.relaxed_adapter.evaluate(
            reference_solution,
            allow_unserved=False
        )
    )

    assert adapter_result["feasible"]

    assert adapter_result["hard_feasible"]

    assert abs(

        adapter_result["z_total"]

        - evaluation["z_hard"]

    ) < 1e-9

    print("Relaxed adapter passed!")

    # TEST 4: Partial solution evaluation

    print("\n--- Partial Evaluation Test ---")

    partial = engine.destroy.remove_customer(

        reference_solution,

        7
    )

    assert partial is not None

    partial_eval = engine.relaxed_adapter.evaluate(
        partial,
        allow_unserved=True
    )

    assert partial_eval["feasible"]

    assert not partial_eval["complete"]

    assert partial_eval["z_unserved_penalty"] == 1000

    print("Partial evaluation passed!")

    # TEST 5: Temporal relaxation

    print("\n--- Temporal Relaxation Test ---")

    time_instance = replace(

        instance,

        customers=tuple(

            replace(
                customer,
                time_window=(0, 1)
            )

            if customer.customer_id == 14

            else customer

            for customer in instance.customers
        )
    )

    relaxed_engine = ALNS(

        time_instance,

        config,

        DistanceMatrix(time_instance),

        seed=0
    )

    relaxed_engine.configure_mode(True)

    relaxed_result = (
        relaxed_engine.relaxed_adapter.evaluate(
            reference_solution,
            allow_unserved=False
        )
    )

    assert relaxed_result["feasible"]

    assert not relaxed_result["hard_feasible"]

    assert relaxed_result["z_tw_penalty"] > 0

    hierarchy_result = (
        relaxed_engine.hierarchy.evaluate(
            reference_solution
        )
    )

    assert hierarchy_result["relaxed_feasible"]

    assert not hierarchy_result["hard_feasible"]

    assert not hierarchy_result["eligible_for_global_best"]

    assert hierarchy_result["time_violation"] > 0

    assert math.isinf(hierarchy_result["z_hard"])

    print("Relaxed global best eligibility protection passed!")

    print("Temporal relaxation passed!")

    # TEST 6: Relaxed destroy and repair

    print("\n--- Relaxed Operator Integration Test ---")

    destroyed = relaxed_engine.destroy.destroy(

        reference_solution,

        operator="D4",

        q=3
    )

    assert destroyed["structural_feasible"]

    repaired = relaxed_engine.repair.repair(

        destroyed["solution"],

        operator="R1",

        use_fallback=False
    )

    assert repaired["complete"]

    assert repaired["success"]

    repaired_eval = (
        relaxed_engine.hierarchy.evaluate(
            repaired["solution"]
        )
    )

    assert repaired_eval["relaxed_feasible"]

    print("Relaxed operator integration passed!")

    # TEST 7: Main ALNS optimization

    print("\n--- ALNS Optimization Test ---")

    result = engine.run(

        iterations=10,

        allow_relaxed=True,

        verbose=True
    )

    assert result["success"]

    assert result["complete"]

    assert result["feasible"]

    assert result["best_cost"] <= (

        result["initial_cost"] + 1e-9
    )

    engine.print_report(result)

    print("ALNS optimization passed!")

    # TEST 8: Convergence history

    print("\n--- Convergence Test ---")

    assert len(result["best_history"]) == 11

    assert len(result["current_history"]) == 11

    assert len(result["history"]) == 10

    assert all(

        result["best_history"][i + 1]

        <= result["best_history"][i] + 1e-9

        for i in range(10)
    )

    print("Convergence passed!")

    # TEST 9: Customer conservation

    print("\n--- Customer Conservation Test ---")

    customers = (

        result["best_solution"]

        .get_served_customers()
    )

    assert len(customers) == 15

    assert set(customers) == set(
        range(1, 16)
    )

    assert not result[
        "best_solution"
    ].unserved_customers

    print("Customer conservation passed!")

    # TEST 10: Final hard feasibility

    print("\n--- Hard Feasibility Test ---")

    validation = (

        engine.hierarchy.validator

        .validate_solution(

            result["best_solution"],

            allow_unserved=False,

            fail_fast=False
        )
    )

    assert validation["feasible"]

    assert validation["violation_count"] == 0

    print("Hard feasibility passed!")

    # TEST 11: Objective consistency

    print("\n--- Objective Consistency Test ---")

    strict_eval = (

        engine.hierarchy.objective.evaluate(
            result["best_solution"]
        )
    )

    assert strict_eval["feasible"]

    assert abs(

        strict_eval["z_total"]

        - result["best_cost"]

    ) < 1e-9

    print("Objective consistency passed!")

    # TEST 12: Iteration accounting

    print("\n--- Iteration Accounting Test ---")

    assert engine.sa.iteration == 10

    assert engine.weights.iteration == 10

    assert engine.hierarchy.iteration == 10

    statistics = result["statistics"]

    assert (

        statistics["accepted"]

        + statistics["rejected"]

        == 10
    )

    print("Iteration accounting passed!")

    # TEST 13: Strict mode for TS-ALNS

    print("\n--- Strict Mode Test ---")

    strict_result = engine.run(

        initial_solution=reference_solution,

        iterations=5,

        allow_relaxed=False,

        enable_cross_cluster=False,

        verbose=False
    )

    assert strict_result["success"]

    assert strict_result["statistics"][
        "relaxed_accepted"
    ] == 0

    assert all(

        event["current_hard_feasible"]

        for event in strict_result["history"]
    )

    print("Strict mode passed!")

    # TEST 14: External initial solution

    print("\n--- External Initial Solution Test ---")

    external_result = engine.run(

        initial_solution=reference_solution,

        iterations=3,

        verbose=False
    )

    assert external_result[
        "initial_solution"
    ] == reference_solution

    assert reference_solution == original

    print("External initial solution passed!")

    # TEST 15: Reproducibility

    print("\n--- Reproducibility Test ---")

    first = engine.run(

        initial_solution=reference_solution,

        iterations=3,

        verbose=False
    )

    second = engine.run(

        initial_solution=reference_solution,

        iterations=3,

        verbose=False
    )

    assert first["best_solution"] == (
        second["best_solution"]
    )

    assert first["best_history"] == (
        second["best_history"]
    )

    print("Reproducibility passed!")

    # TEST 16: Stochastic optimization

    print("\n--- Stochastic Optimization Test ---")

    stochastic_config = deepcopy(config)

    stochastic_config.data[
        "deterministic"
    ] = False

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

    stochastic_engine = ALNS(

        stochastic_instance,

        stochastic_config,

        DistanceMatrix(stochastic_instance),

        seed=0
    )

    stochastic_result = stochastic_engine.run(

        initial_solution=reference_solution,

        iterations=3,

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

    # TEST 17: Multi-vehicle cross-cluster

    print("\n--- Cross-Cluster Integration Test ---")

    multi_instance = replace(

        instance,

        vehicle_pair_count=3,

        trucks=tuple(

            replace(
                instance.trucks[0],
                truck_id=pair_id
            )

            for pair_id in range(1, 4)
        ),

        drones=tuple(

            replace(
                instance.drones[0],
                drone_id=pair_id
            )

            for pair_id in range(1, 4)
        )
    )

    multi_config = deepcopy(config)

    multi_config.data["etprc"]["k_cluster"] = 3

    multi_config.data["alns"][
        "cross_group_frequency"
    ] = 1

    multi_engine = ALNS(

        multi_instance,

        multi_config,

        DistanceMatrix(multi_instance),

        seed=0
    )

    multi_result = multi_engine.run(

        iterations=2,

        allow_relaxed=False,

        enable_cross_cluster=True,

        verbose=True
    )

    assert multi_result["success"]

    assert multi_result["statistics"][
        "cross_cluster_attempts"
    ] == 2

    assert multi_result["objective"][
        "hard_feasible"
    ]

    print("Cross-cluster integration passed!")

    # TEST 18: Invalid iteration count

    print("\n--- Invalid Iteration Test ---")

    try:

        engine.run(
            iterations=0,
            verbose=False
        )

        raise AssertionError(
            "Invalid iteration count accepted"
        )

    except ValueError:

        pass

    print("Invalid iteration passed!")

    # TEST 19: Original solution unchanged

    print("\n--- Original Solution Test ---")

    assert reference_solution == original

    print("Original solution unchanged!")

    print("\nALL ALNS INTEGRATION TESTS PASSED!")
