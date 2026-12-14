
from models import Instance, Customer, Solution
from config import Config


class TimeWindowValidator:

    EPSILON = 1e-9

    def __init__(
        self,
        instance: Instance,
        config: Config
    ):

        self.instance = instance

        self.config = config

        self.depot_earliest = config.get(
            "time",
            "depot_earliest"
        )

        self.depot_latest = config.get(
            "time",
            "depot_latest"
        )

        self.max_truck_wait = config.get(
            "constraints",
            "max_truck_wait_time"
        )

    # 1. Individual customer time window

    def check_customer_time_window(
        self,
        customer: Customer,
        arrival_time
    ):

        earliest, latest = customer.time_window

        violations = []

        early_time = max(
            0.0,
            earliest - arrival_time
        )

        late_time = max(
            0.0,
            arrival_time - latest
        )

        if early_time > self.EPSILON:

            violations.append({
                "reason": "Early customer arrival",
                "customer_id": customer.customer_id,
                "arrival_time": arrival_time,
                "earliest": earliest,
                "violation_time": early_time
            })

        if late_time > self.EPSILON:

            violations.append({
                "reason": "Late customer arrival",
                "customer_id": customer.customer_id,
                "arrival_time": arrival_time,
                "latest": latest,
                "violation_time": late_time
            })

        return {
            "feasible": len(violations) == 0,
            "customer_id": customer.customer_id,
            "arrival_time": arrival_time,
            "earliest": earliest,
            "latest": latest,
            "early_time": early_time,
            "late_time": late_time,
            "total_violation_time": (
                early_time + late_time
            ),
            "violations": violations
        }

    # 2. All customer time windows

    def check_customer_arrivals(
        self,
        customer_arrivals
    ):

        customer_results = []

        violations = []

        total_early_time = 0.0

        total_late_time = 0.0

        for customer_id, arrival_time in (
            customer_arrivals.items()
        ):

            customer = self.instance.get_customer(
                customer_id
            )

            result = self.check_customer_time_window(
                customer,
                arrival_time
            )

            customer_results.append(result)

            total_early_time += result["early_time"]

            total_late_time += result["late_time"]

            violations.extend(
                result["violations"]
            )

        return {
            "feasible": len(violations) == 0,
            "checked_customers": len(customer_results),
            "total_early_time": total_early_time,
            "total_late_time": total_late_time,
            "total_violation_time": (
                total_early_time + total_late_time
            ),
            "customer_results": customer_results,
            "violations": violations
        }

    # 3. Maximum truck waiting time

    def check_truck_waiting(
        self,
        timeline_result
    ):

        violations = []

        total_waiting = 0.0

        maximum_waiting = 0.0

        total_excess_waiting = 0.0

        for event in timeline_result["sortie_timeline"]:

            waiting = event["truck_wait"]

            total_waiting += waiting

            maximum_waiting = max(
                maximum_waiting,
                waiting
            )

            excess = max(
                0.0,
                waiting - self.max_truck_wait
            )

            total_excess_waiting += excess

            if excess > self.EPSILON:

                violations.append({
                    "reason": "Maximum truck waiting exceeded",
                    "sortie_index": event["sortie_index"],
                    "waiting_time": waiting,
                    "maximum_allowed": self.max_truck_wait,
                    "violation_time": excess
                })

        return {
            "feasible": len(violations) == 0,
            "total_waiting": total_waiting,
            "maximum_waiting": maximum_waiting,
            "total_excess_waiting": total_excess_waiting,
            "violations": violations
        }

    # 4. Planning horizon

    def check_planning_horizon(
        self,
        timeline_result
    ):

        violations = []

        truck_timeline = timeline_result[
            "truck_timeline"
        ]

        start_time = truck_timeline[0]["arrival"]

        end_time = timeline_result["total_duration"]

        early_start = max(
            0.0,
            self.depot_earliest - start_time
        )

        overtime = max(
            0.0,
            end_time - self.depot_latest
        )

        if early_start > self.EPSILON:

            violations.append({
                "reason": "Operation starts too early",
                "start_time": start_time,
                "earliest_allowed": self.depot_earliest,
                "violation_time": early_start
            })

        if overtime > self.EPSILON:

            violations.append({
                "reason": "Planning horizon exceeded",
                "end_time": end_time,
                "latest_allowed": self.depot_latest,
                "violation_time": overtime
            })

        return {
            "feasible": len(violations) == 0,
            "start_time": start_time,
            "end_time": end_time,
            "duration": end_time - start_time,
            "early_start": early_start,
            "overtime": overtime,
            "violations": violations
        }

    # 5. Integrated vehicle pair time validation

    def check_pair_time(
        self,
        pair,
        timeline_result
    ):

        violations = []

        customer_result = self.check_customer_arrivals(
            timeline_result["customer_arrivals"]
        )

        waiting_result = self.check_truck_waiting(
            timeline_result
        )

        horizon_result = self.check_planning_horizon(
            timeline_result
        )

        violations.extend(
            customer_result["violations"]
        )

        violations.extend(
            waiting_result["violations"]
        )

        violations.extend(
            horizon_result["violations"]
        )

        total_violation_time = (
            customer_result["total_violation_time"]
            + waiting_result["total_excess_waiting"]
            + horizon_result["early_start"]
            + horizon_result["overtime"]
        )

        return {
            "feasible": len(violations) == 0,
            "pair_id": pair.pair_id,
            "customer_result": customer_result,
            "waiting_result": waiting_result,
            "horizon_result": horizon_result,
            "total_violation_time": total_violation_time,
            "violation_count": len(violations),
            "violations": violations
        }

    # 6. Integrated solution time validation

    def check_solution_time(
        self,
        solution: Solution,
        timelines
    ):

        violations = []

        pair_results = []

        total_violation_time = 0.0

        makespan = 0.0

        for pair in solution.vehicle_pairs:

            if pair.pair_id not in timelines:

                violations.append({
                    "reason": "Missing vehicle timeline",
                    "pair_id": pair.pair_id
                })

                continue

            timeline_result = timelines[
                pair.pair_id
            ]

            result = self.check_pair_time(
                pair,
                timeline_result
            )

            pair_results.append(result)

            total_violation_time += result[
                "total_violation_time"
            ]

            makespan = max(
                makespan,
                timeline_result["total_duration"]
            )

            for violation in result["violations"]:

                violations.append({
                    **violation,
                    "pair_id": pair.pair_id
                })

        return {
            "feasible": len(violations) == 0,
            "pair_results": pair_results,
            "makespan": makespan,
            "total_violation_time": total_violation_time,
            "violation_count": len(violations),
            "violations": violations
        }


# ==================================================
# TESTS
# ==================================================

if __name__ == "__main__":

    from pathlib import Path
    from dataclasses import replace
    from copy import deepcopy

    from data_loader import load_instance, load_solution
    from distance import DistanceMatrix
    from synchronization import SynchronizationCalculator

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

    synchronization = SynchronizationCalculator(
        instance,
        matrix,
        config
    )

    validator = TimeWindowValidator(
        instance,
        config
    )

    pair = solution.vehicle_pairs[0]

    truck = instance.trucks[0]

    drone = instance.drones[0]

    timeline = synchronization.simulate_timeline(
        pair,
        truck,
        drone
    )

    # TEST 1: Individual customer time window

    print("\n--- Individual Time Window Tests ---")

    customer = replace(
        instance.get_customer(1),
        time_window=(60.0, 120.0)
    )

    test_cases = [

        ("Valid arrival", 90.0, True),

        ("Early arrival", 50.0, False),

        ("Late arrival", 130.0, False),

        ("Earliest boundary", 60.0, True),

        ("Latest boundary", 120.0, True),

        ("Below earliest", 59.99, False),

        ("Above latest", 120.01, False)
    ]

    for name, arrival, expected in test_cases:

        result = validator.check_customer_time_window(
            customer,
            arrival
        )

        print(
            name,
            "| Arrival:", arrival,
            "| Feasible:", result["feasible"],
            "| Violation:", result["total_violation_time"]
        )

        assert result["feasible"] == expected

    # TEST 2: Reference customer arrivals

    print("\n--- Reference Customer Arrivals ---")

    result = validator.check_customer_arrivals(
        timeline["customer_arrivals"]
    )

    print(
        "Checked customers:",
        result["checked_customers"]
    )

    print(
        "Feasible:",
        result["feasible"]
    )

    assert result["feasible"] is True

    assert result["checked_customers"] == 15

    # TEST 3: Truck waiting time

    print("\n--- Truck Waiting Test ---")

    result = validator.check_truck_waiting(
        timeline
    )

    print(
        "Maximum waiting:",
        result["maximum_waiting"]
    )

    print(
        "Total waiting:",
        result["total_waiting"]
    )

    assert result["feasible"] is True

    # TEST 4: Excessive truck waiting

    print("\n--- Excessive Truck Waiting Test ---")

    invalid_timeline = deepcopy(timeline)

    invalid_timeline["sortie_timeline"][0][
        "truck_wait"
    ] = 45.0

    result = validator.check_truck_waiting(
        invalid_timeline
    )

    assert result["feasible"] is False

    assert abs(
        result["total_excess_waiting"] - 15.0
    ) < 1e-9

    print("Excess waiting correctly detected!")

    # TEST 5: Exact waiting boundary

    print("\n--- Waiting Boundary Test ---")

    boundary_timeline = deepcopy(timeline)

    boundary_timeline["sortie_timeline"][0][
        "truck_wait"
    ] = 30.0

    result = validator.check_truck_waiting(
        boundary_timeline
    )

    assert result["feasible"] is True

    print("Waiting boundary passed!")

    # TEST 6: Planning horizon

    print("\n--- Planning Horizon Test ---")

    result = validator.check_planning_horizon(
        timeline
    )

    print("Start time:", result["start_time"])

    print("End time:", result["end_time"])

    print("Duration:", result["duration"])

    assert result["feasible"] is True

    # TEST 7: Planning horizon exceeded

    print("\n--- Horizon Violation Test ---")

    invalid_timeline = deepcopy(timeline)

    invalid_timeline["total_duration"] = 500.0

    result = validator.check_planning_horizon(
        invalid_timeline
    )

    assert result["feasible"] is False

    assert abs(result["overtime"] - 20.0) < 1e-9

    print("Horizon violation correctly detected!")

    # TEST 8: Exact horizon boundary

    print("\n--- Horizon Boundary Test ---")

    boundary_timeline = deepcopy(timeline)

    boundary_timeline["total_duration"] = 480.0

    result = validator.check_planning_horizon(
        boundary_timeline
    )

    assert result["feasible"] is True

    print("Horizon boundary passed!")

    # TEST 9: Integrated pair time

    print("\n--- Integrated Pair Time Test ---")

    result = validator.check_pair_time(
        pair,
        timeline
    )

    assert result["feasible"] is True

    assert result["violation_count"] == 0

    print("Integrated pair time passed!")

    # TEST 10: Integrated solution time

    print("\n--- Integrated Solution Time Test ---")

    timelines = {
        pair.pair_id: timeline
    }

    result = validator.check_solution_time(
        solution,
        timelines
    )

    assert result["feasible"] is True

    assert result["violation_count"] == 0

    print("Makespan:", result["makespan"])

    print("Integrated solution time passed!")

    # TEST 11: Multiple violations

    print("\n--- Multiple Violations Test ---")

    invalid_timeline = deepcopy(timeline)

    invalid_timeline["customer_arrivals"][1] = 490.0

    invalid_timeline["sortie_timeline"][0][
        "truck_wait"
    ] = 45.0

    invalid_timeline["total_duration"] = 500.0

    result = validator.check_pair_time(
        pair,
        invalid_timeline
    )

    assert result["feasible"] is False

    assert result["violation_count"] == 3

    assert abs(
        result["total_violation_time"] - 45.0
    ) < 1e-9

    print("Violation count:", result["violation_count"])

    print(
        "Total violation time:",
        result["total_violation_time"]
    )

    print("Multiple violations correctly detected!")

    # TEST 12: Missing timeline

    print("\n--- Missing Timeline Test ---")

    result = validator.check_solution_time(
        solution,
        {}
    )

    assert result["feasible"] is False

    print("Missing timeline correctly detected!")

    print("\nALL TIME WINDOW TESTS PASSED!")
