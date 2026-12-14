
import math

from models import Instance, Solution
from config import Config
from distance import DistanceMatrix
from objective import ObjectiveCalculator


class HierarchicalFeasibility:

    EPSILON = 1e-9

    PHYSICAL_STAGES = (
        "structural",
        "eligibility",
        "synchronization",
        "capacity",
        "battery"
    )

    def __init__(
        self,
        instance: Instance,
        config: Config,
        matrix: DistanceMatrix
    ):

        self.instance = instance
        self.config = config
        self.matrix = matrix

        self.objective = ObjectiveCalculator(
            instance,
            config,
            matrix
        )

        self.validator = self.objective.validator

        self.beta_init = float(
            config.get(
                "beta_schedule",
                "beta_init"
            )
        )

        self.beta_max = float(
            config.get(
                "beta_schedule",
                "beta_max"
            )
        )

        self.gamma_beta = float(
            config.get(
                "beta_schedule",
                "gamma_beta"
            )
        )

        self.validate_parameters()

        self.reset()

    # 1. Validate penalty parameters

    def validate_parameters(self):

        values = (
            self.beta_init,
            self.beta_max,
            self.gamma_beta
        )

        if not all(
            math.isfinite(value)
            for value in values
        ):

            raise ValueError(
                "Non-finite penalty parameter"
            )

        if self.beta_init <= 0:

            raise ValueError(
                "Initial beta must be positive"
            )

        if self.beta_max < self.beta_init:

            raise ValueError(
                "Maximum beta is too small"
            )

        if self.gamma_beta <= 1:

            raise ValueError(
                "Gamma beta must exceed one"
            )

    # 2. Reset penalty mechanism

    def reset(self):

        self.beta = self.beta_init

        self.iteration = 0

        self.history = []

        self.evaluation_count = 0

        self.statistics = {
            "structural_rejections": 0,
            "physical_rejections": 0,
            "relaxed_solutions": 0,
            "hard_feasible_solutions": 0
        }

    # 3. Structural feasibility

    def check_structural(self, solution):

        return (
            self.validator.structural
            .validate_solution(
                solution,
                self.validator.max_customers_per_sortie,
                allow_unserved=False
            )
        )

    # 4. Physical feasibility

    def check_physical(self, validation):

        failed_stages = []

        for stage in self.PHYSICAL_STAGES:

            if validation.get(
                f"{stage}_feasible"
            ) is not True:

                failed_stages.append(stage)

        return {
            "feasible": not failed_stages,
            "failed_stages": failed_stages
        }

    # 5. Calculate temporal violations

    def calculate_time_violation(
        self,
        validation
    ):

        time_result = validation.get(
            "time_result"
        )

        if time_result is None:

            raise ValueError(
                "Time validation is missing"
            )

        violation = float(
            time_result["total_violation_time"]
        )

        if (
            not math.isfinite(violation)
            or violation < 0
        ):

            raise ValueError(
                "Invalid temporal violation"
            )

        return violation

    # 6. Calculate penalty

    def calculate_penalty(
        self,
        violation,
        beta=None
    ):

        if beta is None:

            beta = self.beta

        if (
            not math.isfinite(violation)
            or violation < 0
        ):

            raise ValueError(
                "Invalid violation amount"
            )

        if (
            not math.isfinite(beta)
            or beta <= 0
        ):

            raise ValueError(
                "Invalid penalty coefficient"
            )

        return beta * violation

    # 7. Presence probability for relaxed routes

    def get_relaxed_probability(
        self,
        customer_id,
        arrival_time
    ):

        if not math.isfinite(arrival_time):

            raise ValueError(
                "Invalid arrival time"
            )

        # Clamp only probability lookup time.
        # Actual arrival and violations stay unchanged.

        lookup_time = min(

            self.objective.depot_latest,

            max(
                self.objective.depot_earliest,
                arrival_time
            )
        )

        return (
            self.objective.get_presence_probability(
                customer_id,
                lookup_time
            )
        )

    # 8. Expected failure cost

    def calculate_expected_failure_cost(
        self,
        timelines
    ):

        total_cost = 0.0

        expected_failures = 0.0

        customer_results = []

        for pair_id, timeline in timelines.items():

            for customer_id, arrival in (
                timeline["customer_arrivals"]
                .items()
            ):

                probability = (
                    self.get_relaxed_probability(
                        customer_id,
                        arrival
                    )
                )

                failure_probability = (
                    1.0 - probability
                )

                recourse_cost = (
                    self.objective
                    .calculate_recourse_cost(
                        customer_id
                    )
                )

                expected_cost = (

                    failure_probability

                    * recourse_cost
                )

                total_cost += expected_cost

                expected_failures += (
                    failure_probability
                )

                customer_results.append({

                    "pair_id": pair_id,

                    "customer_id": customer_id,

                    "arrival_time": arrival,

                    "presence_probability": (
                        probability
                    ),

                    "failure_probability": (
                        failure_probability
                    ),

                    "recourse_cost": recourse_cost,

                    "expected_cost": expected_cost
                })

        return {
            "total_cost": total_cost,
            "expected_failures": expected_failures,
            "customer_results": customer_results
        }

    # 9. Calculate base objective

    def calculate_base_cost(
        self,
        solution,
        validation
    ):

        fixed_cost = (
            self.objective.calculate_fixed_cost(
                solution
            )
        )

        truck_result = (
            self.objective.calculate_truck_cost(
                solution
            )
        )

        battery_result = validation[
            "battery_result"
        ]

        total_energy = battery_result[
            "total_energy"
        ]

        drone_cost = (
            self.objective.calculate_drone_cost(
                total_energy
            )
        )

        failure_result = (
            self.calculate_expected_failure_cost(
                validation["timelines"]
            )
        )

        truck_cost = truck_result["total_cost"]

        failure_cost = failure_result[
            "total_cost"
        ]

        operational_cost = (

            fixed_cost

            + truck_cost

            + drone_cost
        )

        base_cost = (

            operational_cost

            + failure_cost
        )

        return {
            "z_fixed": fixed_cost,
            "z_truck": truck_cost,
            "z_drone": drone_cost,
            "z_fail_expected": failure_cost,
            "z_operational": operational_cost,
            "z_base": base_cost,
            "total_truck_distance": (
                truck_result["total_distance"]
            ),
            "total_drone_energy": total_energy,
            "expected_failures": (
                failure_result["expected_failures"]
            ),
            "failure_details": (
                failure_result["customer_results"]
            )
        }

    # 10. Rejected candidate result

    def rejected_result(
        self,
        solution,
        validation,
        reason,
        structural_feasible=False
    ):

        return {
            "solution": solution,
            "structural_feasible": structural_feasible,
            "relaxed_feasible": False,
            "hard_feasible": False,
            "eligible_for_sa": False,
            "eligible_for_global_best": False,
            "complete": not solution.unserved_customers,
            "z_base": math.inf,
            "z_total": math.inf,
            "z_relaxed": math.inf,
            "z_hard": math.inf,
            "z_tw_penalty": math.inf,
            "time_violation": None,
            "beta": self.beta,
            "reason": reason,
            "validation": validation
        }

    # 11. Hierarchical evaluation

    def evaluate(
        self,
        solution: Solution
    ):

        self.evaluation_count += 1

        # LEVEL 1: Structural feasibility

        structural = self.check_structural(
            solution
        )

        if not structural["feasible"]:

            self.statistics[
                "structural_rejections"
            ] += 1

            return self.rejected_result(
                solution,
                structural,
                "Structural feasibility failed"
            )

        # LEVEL 2: Physical feasibility

        validation = (
            self.validator.validate_solution(
                solution,
                allow_unserved=False,
                fail_fast=False
            )
        )

        physical = self.check_physical(
            validation
        )

        if not physical["feasible"]:

            self.statistics[
                "physical_rejections"
            ] += 1

            return self.rejected_result(

                solution,

                validation,

                "Physical feasibility failed: "
                + ", ".join(
                    physical["failed_stages"]
                ),

                structural_feasible=True
            )

        # Temporal constraints are relaxed

        time_violation = (
            self.calculate_time_violation(
                validation
            )
        )

        base = self.calculate_base_cost(
            solution,
            validation
        )

        penalty = self.calculate_penalty(
            time_violation
        )

        relaxed_cost = (
            base["z_base"] + penalty
        )

        # LEVEL 3: Hard feasibility

        hard_feasible = validation["feasible"]

        if hard_feasible:

            self.statistics[
                "hard_feasible_solutions"
            ] += 1

        else:

            self.statistics[
                "relaxed_solutions"
            ] += 1

        return {

            **base,

            "solution": solution,

            "structural_feasible": True,

            "relaxed_feasible": True,

            "hard_feasible": hard_feasible,

            "eligible_for_sa": True,

            "eligible_for_global_best": (
                hard_feasible
            ),

            "complete": True,

            "time_violation": time_violation,

            "z_tw_penalty": penalty,

            "z_total": relaxed_cost,

            "z_relaxed": relaxed_cost,

            "z_hard": (

                base["z_base"]

                if hard_feasible

                else math.inf
            ),

            "beta": self.beta,

            "reason": (

                "Hard feasible"

                if hard_feasible

                else "Temporal constraints relaxed"
            ),

            "validation": validation
        }

    # 12. Relaxed precheck interface

    def precheck_feasible(self, solution):

        result = self.evaluate(solution)

        return result["relaxed_feasible"]

    # 13. Hard feasibility interface

    def hard_feasible(self, solution):

        result = self.evaluate(solution)

        return result["hard_feasible"]

    # 14. Update adaptive penalty

    def update_beta(
        self,
        evaluation,
        accepted
    ):

        old_beta = self.beta

        increased = False

        if (

            accepted

            and evaluation["relaxed_feasible"]

            and not evaluation["hard_feasible"]

            and evaluation["time_violation"]
            > self.EPSILON
        ):

            self.beta = min(

                self.beta_max,

                self.beta * self.gamma_beta
            )

            increased = self.beta > old_beta

        self.iteration += 1

        event = {
            "iteration": self.iteration,
            "accepted": accepted,
            "hard_feasible": (
                evaluation["hard_feasible"]
            ),
            "time_violation": (
                evaluation["time_violation"]
            ),
            "old_beta": old_beta,
            "new_beta": self.beta,
            "increased": increased
        }

        self.history.append(event)

        return event

    # 15. Recalculate cost with current beta

    def reprice(self, evaluation):

        if not evaluation["relaxed_feasible"]:

            return math.inf

        return (

            evaluation["z_base"]

            + self.calculate_penalty(
                evaluation["time_violation"]
            )
        )

    # 16. Global best eligibility

    def can_update_global_best(
        self,
        evaluation,
        best_cost
    ):

        return (

            evaluation["hard_feasible"]

            and evaluation["complete"]

            and evaluation["z_hard"]
            < best_cost - self.EPSILON
        )

    # 17. Get summary

    def get_summary(self):

        return {
            "iterations": self.iteration,
            "evaluations": self.evaluation_count,
            "initial_beta": self.beta_init,
            "current_beta": self.beta,
            "maximum_beta": self.beta_max,
            "gamma_beta": self.gamma_beta,
            **self.statistics
        }

    # 18. Print report

    def print_report(self, result):

        print("\n" + "=" * 60)

        print("HIERARCHICAL FEASIBILITY REPORT")

        print("=" * 60)

        print(
            "Structural feasible:",
            result["structural_feasible"]
        )

        print(
            "Relaxed feasible:",
            result["relaxed_feasible"]
        )

        print(
            "Hard feasible:",
            result["hard_feasible"]
        )

        print(
            "Eligible for SA:",
            result["eligible_for_sa"]
        )

        print(
            "Eligible for global best:",
            result["eligible_for_global_best"]
        )

        print(
            "Time violation:",
            result["time_violation"]
        )

        print(
            "Beta:",
            result["beta"]
        )

        print(
            "Base cost:",
            result["z_base"]
        )

        print(
            "Temporal penalty:",
            result["z_tw_penalty"]
        )

        print(
            "Relaxed cost:",
            result["z_relaxed"]
        )

        print(
            "Hard cost:",
            result["z_hard"]
        )

        print(
            "Reason:",
            result["reason"]
        )

        print("=" * 60)


# ==================================================
# TESTS
# ==================================================

if __name__ == "__main__":

    from pathlib import Path
    from copy import deepcopy
    from dataclasses import replace
    from efprc import EFPRC

    from data_loader import (
        load_instance,
        load_solution
    )

    from simulated_annealing import (
        SimulatedAnnealing
    )

    from adaptive_weights import (
        AdaptiveOperatorWeights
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
    # under the current feasibility rules.

    reference_result = EFPRC(
        instance,
        config,
        matrix,
        seed=0
    ).run()

    assert reference_result["success"], (
        "EFPRC could not generate a valid test solution"
    )

    solution = reference_result["solution"]

    original = deepcopy(solution)

    hierarchy = HierarchicalFeasibility(
        instance,
        config,
        matrix
    )

    # TEST 1: Initial parameters

    print("\n--- Initial Parameters Test ---")

    assert hierarchy.beta == 10

    assert hierarchy.beta_max == 1000

    assert hierarchy.gamma_beta == 1.1

    print("Initial parameters passed!")

    # TEST 2: Hard feasible solution

    print("\n--- Hard Feasibility Test ---")

    hard = hierarchy.evaluate(solution)

    hierarchy.print_report(hard)

    assert hard["structural_feasible"]

    assert hard["relaxed_feasible"]

    assert hard["hard_feasible"]

    assert hard["eligible_for_sa"]

    assert hard["eligible_for_global_best"]

    assert hard["time_violation"] == 0

    assert hard["z_tw_penalty"] == 0

    print("Hard feasibility passed!")

    # TEST 3: Objective consistency

    print("\n--- Objective Consistency Test ---")

    reference = hierarchy.objective.evaluate(
        solution
    )

    assert reference["feasible"]

    assert abs(

        hard["z_base"]

        - reference["z_total"]

    ) < 1e-9

    assert abs(

        hard["z_relaxed"]

        - reference["z_total"]

    ) < 1e-9

    print("Reference cost:", reference["z_total"])

    print("Objective consistency passed!")

    # TEST 4: Structural violation

    print("\n--- Structural Violation Test ---")

    invalid = deepcopy(solution)

    customer_id = (
        invalid.vehicle_pairs[0]
        .sorties[0]
        .customers[0]
    )

    invalid.vehicle_pairs[0].truck_route.insert(
        1,
        customer_id
    )

    result = hierarchy.evaluate(invalid)

    assert not result["structural_feasible"]

    assert not result["relaxed_feasible"]

    assert not result["eligible_for_sa"]

    assert math.isinf(result["z_total"])

    print("Structural violation passed!")

    # TEST 5: Incomplete solution

    print("\n--- Incomplete Solution Test ---")

    incomplete = deepcopy(solution)

    incomplete.vehicle_pairs[0].truck_route.remove(
        7
    )

    incomplete.unserved_customers.append(7)

    result = hierarchy.evaluate(incomplete)

    assert not result["structural_feasible"]

    assert not result["complete"]

    assert not result["eligible_for_sa"]

    print("Incomplete solution passed!")

    # TEST 6: Capacity violation



    print("\n--- Capacity Violation Test ---")

    capacity_instance = replace(

        instance,

        trucks=tuple(

            replace(
                truck,
                capacity=20
            )

            for truck in instance.trucks
        )
    )

    capacity_hierarchy = HierarchicalFeasibility(

        capacity_instance,

        config,

        DistanceMatrix(capacity_instance)
    )

    result = capacity_hierarchy.evaluate(
        solution
    )

    assert result["structural_feasible"]

    assert not result["relaxed_feasible"]

    assert not result["eligible_for_sa"]

    assert not result["hard_feasible"]

    assert not result["eligible_for_global_best"]

    assert math.isinf(result["z_total"])

    assert "capacity" in result["reason"]


    print("Capacity violation passed!")

    # TEST 7: Battery violation

    print("\n--- Battery Violation Test ---")

    battery_instance = replace(

        instance,

        drones=tuple(

            replace(
                drone,
                energy_wh=100
            )

            for drone in instance.drones
        )
    )

    battery_hierarchy = HierarchicalFeasibility(

        battery_instance,

        config,

        DistanceMatrix(battery_instance)
    )

    result = battery_hierarchy.evaluate(
        solution
    )

    assert result["structural_feasible"]

    assert not result["relaxed_feasible"]

    assert not result["hard_feasible"]

    assert not result["eligible_for_sa"]

    assert not result["eligible_for_global_best"]

    assert math.isinf(result["z_total"])

    assert "battery" in result["reason"]

    print("Battery violation passed!")

    # TEST 8: Relaxed temporal feasibility

    print("\n--- Relaxed Time Feasibility Test ---")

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

    relaxed_hierarchy = HierarchicalFeasibility(

        time_instance,

        config,

        DistanceMatrix(time_instance)
    )

    relaxed = relaxed_hierarchy.evaluate(
        solution
    )

    relaxed_hierarchy.print_report(relaxed)

    assert relaxed["structural_feasible"]

    assert relaxed["relaxed_feasible"]

    assert not relaxed["hard_feasible"]

    assert relaxed["eligible_for_sa"]

    assert not relaxed["eligible_for_global_best"]

    assert relaxed["time_violation"] > 0

    assert math.isfinite(relaxed["z_relaxed"])

    assert math.isinf(relaxed["z_hard"])

    print("Relaxed time feasibility passed!")

    # TEST 9: Penalty calculation

    print("\n--- Penalty Calculation Test ---")

    assert hierarchy.calculate_penalty(5) == 50

    assert hierarchy.calculate_penalty(0) == 0

    assert abs(

        relaxed["z_tw_penalty"]

        - relaxed["time_violation"] * 10

    ) < 1e-9

    assert abs(

        relaxed["z_relaxed"]

        - relaxed["z_base"]

        - relaxed["z_tw_penalty"]

    ) < 1e-9

    print("Penalty calculation passed!")

    # TEST 10: Adaptive beta increase

    print("\n--- Adaptive Beta Test ---")

    event = relaxed_hierarchy.update_beta(

        relaxed,

        accepted=True
    )

    assert event["increased"]

    assert event["old_beta"] == 10

    assert abs(

        event["new_beta"] - 11

    ) < 1e-9

    print("Adaptive beta passed!")

    # TEST 11: Repricing

    print("\n--- Repricing Test ---")

    repriced = relaxed_hierarchy.reprice(
        relaxed
    )

    assert repriced > relaxed["z_relaxed"]

    assert abs(

        repriced

        - relaxed["z_base"]

        - 11 * relaxed["time_violation"]

    ) < 1e-9

    print("Repricing passed!")

    # TEST 12: Rejected candidate beta

    print("\n--- Rejected Candidate Beta Test ---")

    old_beta = relaxed_hierarchy.beta

    relaxed_hierarchy.update_beta(

        relaxed,

        accepted=False
    )

    assert relaxed_hierarchy.beta == old_beta

    print("Rejected candidate beta passed!")

    # TEST 13: Hard feasible beta

    print("\n--- Hard Feasible Beta Test ---")

    old_beta = hierarchy.beta

    hierarchy.update_beta(

        hard,

        accepted=True
    )

    assert hierarchy.beta == old_beta

    print("Hard feasible beta passed!")

    # TEST 14: Maximum beta

    print("\n--- Maximum Beta Test ---")

    for _ in range(200):

        relaxed_hierarchy.update_beta(

            relaxed,

            accepted=True
        )

    assert relaxed_hierarchy.beta == (
        relaxed_hierarchy.beta_max
    )

    print("Maximum beta passed!")

    # TEST 15: Global best protection

    print("\n--- Global Best Protection Test ---")

    assert hierarchy.can_update_global_best(

        hard,

        math.inf
    )

    assert not hierarchy.can_update_global_best(

        hard,

        hard["z_hard"]
    )

    assert not relaxed_hierarchy.can_update_global_best(

        relaxed,

        math.inf
    )

    print("Global best protection passed!")

    # TEST 16: Stochastic objective consistency

    print("\n--- Stochastic Consistency Test ---")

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
                    0.35,
                    0.50,
                    0.95,
                    0.85,
                    0.70,
                    0.60,
                    0.55,
                    0.45
                )
            )

            for customer in instance.customers
        )
    )

    stochastic_hierarchy = HierarchicalFeasibility(

        stochastic_instance,

        stochastic_config,

        DistanceMatrix(stochastic_instance)
    )

    stochastic = stochastic_hierarchy.evaluate(
        solution
    )

    stochastic_reference = (
        stochastic_hierarchy.objective.evaluate(
            solution
        )
    )

    assert stochastic["hard_feasible"]

    assert stochastic["z_fail_expected"] > 0

    assert abs(

        stochastic["z_base"]

        - stochastic_reference["z_total"]

    ) < 1e-9

    print("Stochastic consistency passed!")

    # TEST 17: Out-of-horizon probability

    print("\n--- Probability Boundary Test ---")

    probability = (
        stochastic_hierarchy
        .get_relaxed_probability(
            1,
            600
        )
    )

    assert abs(probability - 0.45) < 1e-9

    probability = (
        stochastic_hierarchy
        .get_relaxed_probability(
            1,
            -10
        )
    )

    assert abs(probability - 0.35) < 1e-9

    print("Probability boundary passed!")

    # TEST 18: SA integration

    print("\n--- SA Integration Test ---")

    sa = SimulatedAnnealing(
        config,
        seed=0
    )

    relaxed_hierarchy.reset()

    relaxed = relaxed_hierarchy.evaluate(
        solution
    )

    decision = sa.step(

        current_cost=relaxed["z_relaxed"] + 10,

        candidate_cost=relaxed["z_relaxed"],

        feasible=relaxed["eligible_for_sa"]
    )

    assert decision["accepted"]

    assert not relaxed["hard_feasible"]

    print("SA integration passed!")

    # TEST 19: Adaptive reward integration

    print("\n--- Adaptive Reward Test ---")

    adaptive = AdaptiveOperatorWeights(
        config,
        seed=0
    )

    reward = adaptive.record_result(

        destroy_operator="D1",

        repair_operator="R1",

        candidate_cost=relaxed["z_relaxed"],

        current_cost=relaxed["z_relaxed"] + 10,

        best_cost=math.inf,

        accepted=True,

        feasible=relaxed["relaxed_feasible"],

        hard_feasible=relaxed["hard_feasible"]
    )

    assert reward["outcome"] == "improvement"

    assert reward["reward"] == 13

    assert reward["outcome"] != "global_best"

    print("Adaptive reward passed!")

    # TEST 20: Invalid parameters

    print("\n--- Invalid Parameters Test ---")

    invalid_config = deepcopy(config)

    invalid_config.data[
        "beta_schedule"
    ]["beta_init"] = -1

    try:

        HierarchicalFeasibility(
            instance,
            invalid_config,
            matrix
        )

        raise AssertionError(
            "Invalid beta accepted"
        )

    except ValueError:

        pass

    print("Invalid parameters passed!")

    # TEST 21: Original solution

    print("\n--- Original Solution Test ---")

    assert solution == original

    print("Original solution unchanged!")

    # TEST 22: Reset

    print("\n--- Reset Test ---")

    relaxed_hierarchy.reset()

    assert relaxed_hierarchy.beta == 10

    assert relaxed_hierarchy.iteration == 0

    assert relaxed_hierarchy.history == []

    assert relaxed_hierarchy.evaluation_count == 0

    assert all(

        count == 0

        for count in (
            relaxed_hierarchy.statistics.values()
        )
    )

    print("Reset passed!")

    # TEST 23: Synchronization failure propagation

    print("\n--- Synchronization Failure Test ---")

    from unittest.mock import patch

    with patch.object(
        hierarchy.validator.synchronization,
        "simulate_timeline",
        side_effect=ValueError(
            "Controlled synchronization failure"
        )
    ):

        result = hierarchy.evaluate(
            deepcopy(solution)
        )

        assert result["structural_feasible"]

        assert not result["relaxed_feasible"]

        assert not result["hard_feasible"]

        assert not result["eligible_for_sa"]

        assert not result["eligible_for_global_best"]

        assert math.isinf(result["z_total"])

        assert "synchronization" in result["reason"]

    # Verify that the original behavior is restored.

    restored = hierarchy.evaluate(solution)

    assert restored["hard_feasible"]

    print("Synchronization failure propagation passed!")


    print(
        "\nALL HIERARCHICAL FEASIBILITY TESTS PASSED!"
    )
