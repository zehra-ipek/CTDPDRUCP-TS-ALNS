
import math

from models import Instance, Solution
from config import Config
from distance import DistanceMatrix
from feasibility import FeasibilityValidator


class ObjectiveCalculator:

    def __init__(
        self,
        instance: Instance,
        config: Config,
        matrix: DistanceMatrix
    ):

        self.instance = instance
        self.config = config
        self.matrix = matrix

        self.validator = FeasibilityValidator(
            instance,
            config,
            matrix
        )

        # Cost parameters

        self.fixed_pair_cost = config.get(
            "cost",
            "fixed_pair_cost"
        )

        self.truck_cost_per_km = config.get(
            "cost",
            "truck_cost_per_km"
        )

        self.drone_energy_cost_per_wh = config.get(
            "cost",
            "drone_energy_cost_per_wh"
        )

        # Time parameters

        self.depot_earliest = config.get(
            "time",
            "depot_earliest"
        )

        self.depot_latest = config.get(
            "time",
            "depot_latest"
        )

        self.num_time_slots = config.get(
            "time",
            "num_time_slots"
        )

        self.slot_duration = (
            self.depot_latest - self.depot_earliest
        ) / self.num_time_slots

        self.deterministic = config.data.get(
            "deterministic",
            False
        )

    # 1. Determine whether a vehicle pair is used

    def is_active_pair(self, pair):

        depot_id = self.instance.depot.depot_id

        has_truck_customers = any(
            node != depot_id
            for node in pair.truck_route
        )

        has_drone_customers = any(
            sortie.customers
            for sortie in pair.sorties
        )

        return (
            has_truck_customers
            or has_drone_customers
        )

    # 2. Fixed vehicle pair cost

    def calculate_fixed_cost(
        self,
        solution: Solution
    ):

        active_pairs = sum(
            1
            for pair in solution.vehicle_pairs
            if self.is_active_pair(pair)
        )

        return active_pairs * self.fixed_pair_cost

    # 3. Truck distance cost

    def calculate_truck_cost(
        self,
        solution: Solution
    ):

        total_distance = 0.0

        for pair in solution.vehicle_pairs:

            distance = self.matrix.truck_route_distance(
                pair.truck_route
            )

            total_distance += distance

        total_cost = (
            total_distance
            * self.truck_cost_per_km
        )

        return {
            "total_distance": total_distance,
            "total_cost": total_cost
        }

    # 4. Drone energy cost

    def calculate_drone_cost(
        self,
        total_energy
    ):

        return (
            total_energy
            * self.drone_energy_cost_per_wh
        )

    # 5. Determine customer time slot

    def get_time_slot(self, arrival_time):

        if not math.isfinite(arrival_time):

            raise ValueError(
                "Invalid arrival time"
            )

        if (
            arrival_time < self.depot_earliest - 1e-9
            or arrival_time > self.depot_latest + 1e-9
        ):

            raise ValueError(
                "Arrival outside planning horizon"
            )

        relative_time = (
            arrival_time - self.depot_earliest
        )

        slot = math.floor(
            relative_time / self.slot_duration
        )

        slot = max(
            0,
            min(slot, self.num_time_slots - 1)
        )

        return slot

    # 6. Customer presence probability

    def get_presence_probability(
        self,
        customer_id,
        arrival_time
    ):

        slot = self.get_time_slot(
            arrival_time
        )

        if self.deterministic:

            return 1.0

        customer = self.instance.get_customer(
            customer_id
        )

        probabilities = customer.home_probabilities

        if len(probabilities) != self.num_time_slots:

            raise ValueError(
                "Invalid probability vector length"
            )

        probability = probabilities[slot]

        if not 0.0 <= probability <= 1.0:

            raise ValueError(
                "Invalid presence probability"
            )

        return probability

    # 7. Surrogate recourse cost

    def calculate_recourse_cost(
        self,
        customer_id
    ):

        depot_id = self.instance.depot.depot_id

        distance = self.matrix.truck_distance(
            depot_id,
            customer_id
        )

        return (
            2.0
            * distance
            * self.truck_cost_per_km
        )

    # 8. Expected customer failure cost

    def calculate_customer_failure_cost(
        self,
        customer_id,
        arrival_time
    ):

        probability = self.get_presence_probability(
            customer_id,
            arrival_time
        )

        failure_probability = (
            1.0 - probability
        )

        recourse_cost = self.calculate_recourse_cost(
            customer_id
        )

        expected_cost = (
            failure_probability
            * recourse_cost
        )

        return {
            "customer_id": customer_id,
            "arrival_time": arrival_time,
            "time_slot": self.get_time_slot(
                arrival_time
            ),
            "presence_probability": probability,
            "failure_probability": failure_probability,
            "recourse_cost": recourse_cost,
            "expected_cost": expected_cost
        }

    # 9. Total expected failure cost

    def calculate_expected_failure_cost(
        self,
        timelines
    ):

        total_cost = 0.0

        expected_failures = 0.0

        customer_results = []

        for pair_id, timeline in timelines.items():

            for customer_id, arrival_time in (
                timeline["customer_arrivals"].items()
            ):

                result = (
                    self.calculate_customer_failure_cost(
                        customer_id,
                        arrival_time
                    )
                )

                total_cost += result[
                    "expected_cost"
                ]

                expected_failures += result[
                    "failure_probability"
                ]

                customer_results.append({
                    "pair_id": pair_id,
                    **result
                })

        return {
            "total_cost": total_cost,
            "expected_failures": expected_failures,
            "customer_results": customer_results
        }

    # 10. Evaluate complete or partial solution

    def evaluate(
        self,
        solution: Solution,
        allow_unserved=False,
        unserved_penalty=1000.0,
        include_preparation=True,
        overlap_service=True,
        enforce_return_reserve=False,
        fail_fast=False
    ):

        if unserved_penalty < 0:

            raise ValueError(
                "Negative unserved penalty"
            )

        feasibility = self.validator.validate_solution(
            solution,
            allow_unserved=allow_unserved,
            fail_fast=fail_fast,
            include_preparation=include_preparation,
            overlap_service=overlap_service,
            enforce_return_reserve=enforce_return_reserve
        )

        # Reject physically infeasible solutions

        if not feasibility["feasible"]:

            return {
                "feasible": False,
                "complete": (
                    len(solution.unserved_customers) == 0
                ),
                "z_total": float("inf"),
                "feasibility": feasibility
            }

        # Fixed cost

        z_fixed = self.calculate_fixed_cost(
            solution
        )

        # Truck cost

        truck_result = self.calculate_truck_cost(
            solution
        )

        z_truck = truck_result["total_cost"]

        # Drone cost

        total_energy = feasibility[
            "battery_result"
        ]["total_energy"]

        z_drone = self.calculate_drone_cost(
            total_energy
        )

        # Expected failure cost

        failure_result = (
            self.calculate_expected_failure_cost(
                feasibility["timelines"]
            )
        )

        z_fail_expected = failure_result[
            "total_cost"
        ]

        # Unserved customer penalty

        unserved_count = len(
            solution.unserved_customers
        )

        z_unserved_penalty = (
            unserved_count * unserved_penalty
        )

        # Operational cost

        z_operational = (
            z_fixed
            + z_truck
            + z_drone
        )

        # Total objective value

        z_total = (
            z_operational
            + z_fail_expected
            + z_unserved_penalty
        )

        return {
            "feasible": True,
            "complete": unserved_count == 0,
            "z_fixed": z_fixed,
            "z_truck": z_truck,
            "z_drone": z_drone,
            "z_fail_expected": z_fail_expected,
            "z_tw_penalty": 0.0,
            "z_unserved_penalty": z_unserved_penalty,
            "z_operational": z_operational,
            "z_total": z_total,
            "total_truck_distance": truck_result[
                "total_distance"
            ],
            "total_drone_energy": total_energy,
            "expected_failures": failure_result[
                "expected_failures"
            ],
            "unserved_count": unserved_count,
            "makespan": feasibility[
                "time_result"
            ]["makespan"],
            "failure_details": failure_result,
            "feasibility": feasibility
        }

    # 11. Print objective report

    def print_report(self, result):

        print("\n" + "=" * 50)
        print("OBJECTIVE FUNCTION REPORT")
        print("=" * 50)

        print("Feasible:", result["feasible"])
        print("Complete:", result["complete"])

        if not result["feasible"]:

            print("Objective: Infinity")

            print(
                "Violations:",
                result["feasibility"]["violations"]
            )

            return

        print(f"Fixed cost:        {result['z_fixed']:.6f}")
        print(f"Truck cost:        {result['z_truck']:.6f}")
        print(f"Drone cost:        {result['z_drone']:.6f}")
        print(f"Expected failure:  {result['z_fail_expected']:.6f}")
        print(f"Unserved penalty:  {result['z_unserved_penalty']:.6f}")

        print("-" * 50)

        print(f"Operational cost:  {result['z_operational']:.6f}")
        print(f"Total objective:   {result['z_total']:.6f}")

        print("-" * 50)

        print(
            "Truck distance:",
            result["total_truck_distance"],
            "km"
        )

        print(
            "Drone energy:",
            result["total_drone_energy"],
            "Wh"
        )

        print(
            "Expected failures:",
            result["expected_failures"]
        )

        print(
            "Makespan:",
            result["makespan"],
            "minutes"
        )

        print("=" * 50)


# ==================================================
# TESTS
# ==================================================

if __name__ == "__main__":

    import json

    from pathlib import Path
    from dataclasses import replace
    from copy import deepcopy

    from data_loader import load_instance, load_solution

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

    solution = load_solution(
        experiment / "solution_detail.json"
    )

    config = Config(
        experiment / "config_used.json"
    )

    matrix = DistanceMatrix(instance)

    calculator = ObjectiveCalculator(
        instance,
        config,
        matrix
    )
    # Preserve original reference

    original_solution = deepcopy(solution)

    print("\n--- Original Reference Rejection Test ---")

    original_result = calculator.evaluate(original_solution)

    assert original_result["feasible"] is False
    assert math.isinf(original_result["z_total"])

    print("Original reference correctly rejected!")

    # Updated reference solution

    solution = deepcopy(original_solution)

    pair = solution.vehicle_pairs[0]

    pair.truck_route = [
        0, 7, 6, 9, 11, 14, 2, 4,
        8, 1, 12, 15, 13, 10, 0
    ]

    pair.sorties = [
        sortie for sortie in pair.sorties
        if sortie.sortie_index == 1
    ]

    # TEST 1: Reference objective

    print("\n--- Reference Objective Test ---")

    result = calculator.evaluate(solution)

    calculator.print_report(result)

    assert result["feasible"] is True
    assert result["complete"] is True

    # Independent expected cost calculation

    expected_fixed = 22.0

    coordinates = {
        customer.customer_id: (customer.x, customer.y)
        for customer in instance.customers
    }

    coordinates[0] = (
        instance.depot.x,
        instance.depot.y
    )

    expected_distance = sum(
        math.dist(coordinates[i], coordinates[j])
        * instance.truck_distance_scale
        for i, j in zip(
            pair.truck_route[:-1],
            pair.truck_route[1:]
        )
    )

    expected_truck = expected_distance * 0.75

    expected_energy = 406.58386782989834

    expected_drone = expected_energy * 0.00248

    expected_total = (
            expected_fixed
            + expected_truck
            + expected_drone
    )

    assert abs(
        result["z_fixed"] - expected_fixed
    ) < 1e-6

    assert abs(
        result["z_truck"] - expected_truck
    ) < 1e-6

    assert abs(
        result["z_drone"] - expected_drone
    ) < 1e-6

    assert abs(
        result["z_total"] - expected_total
    ) < 1e-6

    assert result["z_fail_expected"] == 0.0

    print("Expected truck distance:", expected_distance)
    print("Expected truck cost:", expected_truck)
    print("Expected drone cost:", expected_drone)
    print("Expected total cost:", expected_total)

    print("Reference objective matched!")
    # TEST 2: Fixed cost

    print("\n--- Fixed Cost Test ---")

    pair = solution.vehicle_pairs[0]

    assert calculator.is_active_pair(pair) is True

    unused_pair = replace(
        pair,
        truck_route=[0, 0],
        sorties=[]
    )

    assert (
        calculator.is_active_pair(unused_pair)
        is False
    )

    unused_solution = replace(
        solution,
        vehicle_pairs=[unused_pair]
    )

    assert calculator.calculate_fixed_cost(
        unused_solution
    ) == 0.0

    print("Fixed cost test passed!")

    # TEST 3: Time slot boundaries

    print("\n--- Time Slot Tests ---")

    slot_tests = [
        (0.0, 0),
        (59.99, 0),
        (60.0, 1),
        (119.99, 1),
        (120.0, 2),
        (240.0, 4),
        (420.0, 7),
        (480.0, 7)
    ]

    for arrival, expected in slot_tests:

        slot = calculator.get_time_slot(
            arrival
        )

        print(
            "Arrival:", arrival,
            "| Slot:", slot
        )

        assert slot == expected

    print("Time slot tests passed!")

    # TEST 4: Deterministic failure cost

    print("\n--- Deterministic Failure Test ---")

    failure = calculator.calculate_customer_failure_cost(
        1,
        90.0
    )

    assert failure["presence_probability"] == 1.0

    assert failure["expected_cost"] == 0.0

    print("Deterministic failure test passed!")

    # TEST 5: Stochastic probability

    print("\n--- Stochastic Probability Test ---")

    stochastic_config = deepcopy(config)

    stochastic_config.data["deterministic"] = False

    stochastic_customers = tuple(

        replace(
            customer,
            home_probabilities=(
                0.8, 0.7, 0.6, 0.5,
                0.4, 0.5, 0.7, 0.9
            )
        )

        if customer.customer_id == 1

        else customer

        for customer in instance.customers
    )

    stochastic_instance = replace(
        instance,
        customers=stochastic_customers
    )

    stochastic_calculator = ObjectiveCalculator(
        stochastic_instance,
        stochastic_config,
        DistanceMatrix(stochastic_instance)
    )

    failure = (
        stochastic_calculator
        .calculate_customer_failure_cost(
            1,
            90.0
        )
    )

    print(failure)

    assert abs(
        failure["presence_probability"] - 0.7
    ) < 1e-9

    assert abs(
        failure["failure_probability"] - 0.3
    ) < 1e-9

    assert abs(
        failure["expected_cost"]
        - 0.3 * failure["recourse_cost"]
    ) < 1e-9

    print("Stochastic probability test passed!")

    # TEST 6: Full stochastic objective

    print("\n--- Stochastic Objective Test ---")

    stochastic_result = stochastic_calculator.evaluate(
        solution
    )

    stochastic_calculator.print_report(
        stochastic_result
    )

    assert stochastic_result["feasible"] is True

    assert stochastic_result["z_fail_expected"] > 0

    assert (
        stochastic_result["z_total"]
        > result["z_total"]
    )

    print("Stochastic objective test passed!")

    # TEST 7: Infeasible solution

    print("\n--- Infeasible Objective Test ---")

    invalid_solution = deepcopy(solution)

    invalid_solution.vehicle_pairs[0].truck_route.insert(
        1,
        5
    )

    invalid_result = calculator.evaluate(
        invalid_solution
    )

    assert invalid_result["feasible"] is False

    assert math.isinf(
        invalid_result["z_total"]
    )

    print("Infeasible solution correctly rejected!")

    # TEST 8: Partial solution

    print("\n--- Partial Solution Objective Test ---")

    partial_solution = deepcopy(solution)

    partial_solution.vehicle_pairs[0].truck_route.remove(
        7
    )

    partial_solution.unserved_customers.append(7)

    partial_result = calculator.evaluate(
        partial_solution,
        allow_unserved=True,
        unserved_penalty=1000.0
    )

    assert partial_result["feasible"] is True

    assert partial_result["complete"] is False

    assert (
        partial_result["z_unserved_penalty"]
        == 1000.0
    )

    print("Partial solution objective test passed!")

    # TEST 9: Reject incomplete final solution

    print("\n--- Incomplete Final Solution Test ---")

    incomplete_result = calculator.evaluate(
        partial_solution,
        allow_unserved=False
    )

    assert incomplete_result["feasible"] is False

    assert math.isinf(
        incomplete_result["z_total"]
    )

    print("Incomplete solution correctly rejected!")

    # TEST 10: Updated reference solution unchanged

    print("\n--- Reference Solution Retest ---")

    final_result = calculator.evaluate(solution)

    assert final_result["feasible"] is True

    assert final_result["complete"] is True

    assert abs(
        final_result["z_total"] - expected_total
    ) < 1e-6

    calculator.print_report(final_result)

    print("\nALL OBJECTIVE FUNCTION TESTS PASSED!")
