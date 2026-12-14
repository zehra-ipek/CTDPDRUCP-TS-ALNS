
from models import Instance, Solution
from config import Config
from distance import DistanceMatrix

from structural import StructuralValidator
from eligibility import EligibilityValidator
from synchronization import SynchronizationCalculator
from capacity import CapacityValidator
from energy import EnergyCalculator
from battery import BatteryValidator
from time_window import TimeWindowValidator


class FeasibilityValidator:

    def __init__(
        self,
        instance: Instance,
        config: Config,
        matrix: DistanceMatrix
    ):

        self.instance = instance
        self.config = config
        self.matrix = matrix

        # Initialize all validators

        self.structural = StructuralValidator(instance)

        self.eligibility = EligibilityValidator(instance)

        self.synchronization = SynchronizationCalculator(
            instance,
            matrix,
            config
        )

        self.capacity = CapacityValidator(instance)

        self.energy = EnergyCalculator(
            instance,
            matrix,
            config
        )

        self.battery = BatteryValidator(
            matrix,
            self.energy
        )

        self.time_window = TimeWindowValidator(
            instance,
            config
        )

        # Configuration parameters

        self.max_customers_per_sortie = config.get(
            "constraints",
            "max_customers_per_sortie"
        )

        self.drone_empty_weight = config.get(
            "vehicle",
            "drone_empty_weight"
        )

        # Vehicle mappings

        self.truck_map = {
            truck.truck_id: truck
            for truck in instance.trucks
        }

        self.drone_map = {
            drone.drone_id: drone
            for drone in instance.drones
        }

    # 1. Initialize validation result

    def create_result(self):

        return {
            "feasible": False,
            "structural_feasible": None,
            "eligibility_feasible": None,
            "synchronization_feasible": None,
            "capacity_feasible": None,
            "battery_feasible": None,
            "time_feasible": None,
            "structural_result": None,
            "eligibility_result": None,
            "capacity_result": None,
            "battery_result": None,
            "time_result": None,
            "timelines": {},
            "violations": [],
            "violation_count": 0,
            "failed_stages": [],
            "completed_stages": []
        }

    # 2. Register validation results

    def register_result(
        self,
        report,
        stage,
        result
    ):

        report[f"{stage}_feasible"] = result[
            "feasible"
        ]

        report[f"{stage}_result"] = result

        report["completed_stages"].append(stage)

        if not result["feasible"]:

            report["failed_stages"].append(stage)

        for violation in result.get(
            "violations", []
        ):

            report["violations"].append({
                **violation,
                "stage": stage
            })

    # 3. Finalize validation report

    def finalize_result(self, report):

        stages = [

            "structural_feasible",

            "eligibility_feasible",

            "synchronization_feasible",

            "capacity_feasible",

            "battery_feasible",

            "time_feasible"
        ]

        report["feasible"] = all(
            report[stage] is True
            for stage in stages
        )

        report["violation_count"] = len(
            report["violations"]
        )

        return report

    # 4. Generate synchronized timelines

    def calculate_timelines(
        self,
        solution: Solution,
        include_preparation=True,
        overlap_service=True
    ):

        timelines = {}

        violations = []

        for pair in solution.vehicle_pairs:

            truck = self.truck_map.get(
                pair.pair_id
            )

            drone = self.drone_map.get(
                pair.pair_id
            )

            if truck is None or drone is None:

                violations.append({
                    "reason": "Vehicle pair not found",
                    "pair_id": pair.pair_id
                })

                continue

            try:

                timeline = (
                    self.synchronization.simulate_timeline(
                        pair,
                        truck,
                        drone,
                        include_preparation=include_preparation,
                        overlap_service=overlap_service
                    )
                )

                timelines[pair.pair_id] = timeline

            except (ValueError, KeyError) as error:

                violations.append({
                    "reason": str(error),
                    "pair_id": pair.pair_id
                })

        return {
            "feasible": len(violations) == 0,
            "timelines": timelines,
            "violations": violations
        }

    # 5. Integrated battery validation

    def check_solution_battery(
        self,
        solution: Solution,
        timelines
    ):

        pair_results = []

        violations = []

        checked_sorties = 0

        total_energy = 0.0

        for pair in solution.vehicle_pairs:

            drone = self.drone_map[pair.pair_id]

            timeline = timelines[pair.pair_id]

            hover_times = {

                event["sortie_index"]:
                    event["drone_wait"]

                for event in timeline["sortie_timeline"]
            }

            sortie_results = []

            pair_energy = 0.0

            for sortie in pair.sorties:

                hover_time = hover_times[
                    sortie.sortie_index
                ]

                result = self.battery.check_sortie(
                    sortie,
                    drone,
                    hover_time
                )

                checked_sorties += 1

                pair_energy += result["total_energy"]

                sortie_results.append({
                    "sortie_index": sortie.sortie_index,
                    "hover_time": hover_time,
                    **result
                })

                for violation in result["violations"]:

                    violations.append({
                        **violation,
                        "pair_id": pair.pair_id,
                        "sortie_index": sortie.sortie_index
                    })

            total_energy += pair_energy

            pair_results.append({
                "pair_id": pair.pair_id,
                "feasible": all(
                    result["feasible"]
                    for result in sortie_results
                ),
                "total_energy": pair_energy,
                "sortie_results": sortie_results
            })

        return {
            "feasible": len(violations) == 0,
            "checked_sorties": checked_sorties,
            "total_energy": total_energy,
            "pair_results": pair_results,
            "violation_count": len(violations),
            "violations": violations
        }

    # 6. Main feasibility validation

    def validate_solution(
        self,
        solution: Solution,
        allow_unserved=False,
        fail_fast=True,
        include_preparation=True,
        overlap_service=True,
        enforce_return_reserve=False
    ):

        report = self.create_result()

        # STAGE 1: Structural validation

        structural_result = (
            self.structural.validate_solution(
                solution,
                self.max_customers_per_sortie,
                allow_unserved=allow_unserved
            )
        )

        self.register_result(
            report,
            "structural",
            structural_result
        )

        # Structural errors prevent safe evaluation

        if not structural_result["feasible"]:

            return self.finalize_result(report)

        # STAGE 2: Eligibility validation

        eligibility_result = (
            self.eligibility.check_solution_eligibility(
                solution
            )
        )

        self.register_result(
            report,
            "eligibility",
            eligibility_result
        )

        if fail_fast and not eligibility_result["feasible"]:

            return self.finalize_result(report)

        # STAGE 3: Synchronization

        synchronization_result = (
            self.calculate_timelines(
                solution,
                include_preparation,
                overlap_service
            )
        )

        self.register_result(
            report,
            "synchronization",
            synchronization_result
        )

        report["timelines"] = synchronization_result[
            "timelines"
        ]

        if not synchronization_result["feasible"]:

            return self.finalize_result(report)

        timelines = report["timelines"]

        # STAGE 4: Capacity validation

        capacity_result = (
            self.capacity.check_solution_capacity(
                solution,
                self.drone_empty_weight,
                timelines,
                enforce_return_reserve
            )
        )

        self.register_result(
            report,
            "capacity",
            capacity_result
        )

        if fail_fast and not capacity_result["feasible"]:

            return self.finalize_result(report)

        # STAGE 5: Battery and range validation

        battery_result = self.check_solution_battery(
            solution,
            timelines
        )

        self.register_result(
            report,
            "battery",
            battery_result
        )

        if fail_fast and not battery_result["feasible"]:

            return self.finalize_result(report)

        # STAGE 6: Time validation

        time_result = (
            self.time_window.check_solution_time(
                solution,
                timelines
            )
        )

        self.register_result(
            report,
            "time",
            time_result
        )

        return self.finalize_result(report)

    # 7. Print validation report

    def print_report(self, report):

        print("\n" + "=" * 50)

        print("FEASIBILITY REPORT")

        print("=" * 50)

        stages = [

            "structural",

            "eligibility",

            "synchronization",

            "capacity",

            "battery",

            "time"
        ]

        for stage in stages:

            status = report[f"{stage}_feasible"]

            if status is True:

                text = "PASSED"

            elif status is False:

                text = "FAILED"

            else:

                text = "NOT CHECKED"

            print(
                f"{stage.capitalize():20s}: {text}"
            )

        print("-" * 50)

        print("Feasible:", report["feasible"])

        print(
            "Violation count:",
            report["violation_count"]
        )

        print(
            "Failed stages:",
            report["failed_stages"]
        )

        if report["battery_result"] is not None:

            print(
                "Total drone energy:",
                report["battery_result"]["total_energy"],
                "Wh"
            )

        if report["time_result"] is not None:

            print(
                "Makespan:",
                report["time_result"]["makespan"],
                "minutes"
            )

        if report["violations"]:

            print("\nViolations:")

            for violation in report["violations"]:

                print(violation)

        print("=" * 50)


# ==================================================
# TESTS
# ==================================================

if __name__ == "__main__":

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

    validator = FeasibilityValidator(
        instance,
        config,
        matrix
    )

    # TEST 1: Reference solution
    # Preserve the original reference solution

    original_solution = deepcopy(solution)

    print("\n--- Original Reference Rejection Test ---")

    report = validator.validate_solution(
        original_solution,
        fail_fast=False
    )

    assert report["feasible"] is False
    assert report["eligibility_feasible"] is False
    assert report["structural_feasible"] is True
    assert report["violation_count"] == 2

    print("Original reference correctly rejected!")

    # Create updated reference solution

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

    print("\n--- Reference Solution Test ---")

    report = validator.validate_solution(
        solution,
        fail_fast=False
    )

    validator.print_report(report)

    assert report["feasible"] is True

    assert report["violation_count"] == 0

    assert len(report["completed_stages"]) == 6

    print("Reference solution passed!")

    # TEST 2: Duplicate customer

    print("\n--- Structural Violation Test ---")

    invalid_solution = deepcopy(solution)

    invalid_solution.vehicle_pairs[0].truck_route.insert(
        1, 5
    )

    report = validator.validate_solution(
        invalid_solution
    )

    assert report["feasible"] is False

    assert report["structural_feasible"] is False

    assert report["capacity_feasible"] is None

    validator.print_report(report)

    print("Structural violation correctly detected!")

    # TEST 3: Drone eligibility violation

    print("\n--- Eligibility Violation Test ---")

    restricted_customers = tuple(

        replace(customer, drone_eligible=False)

        if customer.customer_id == 5

        else customer

        for customer in instance.customers
    )

    restricted_instance = replace(
        instance,
        customers=restricted_customers
    )

    restricted_validator = FeasibilityValidator(
        restricted_instance,
        config,
        DistanceMatrix(restricted_instance)
    )

    report = restricted_validator.validate_solution(
        solution
    )

    assert report["structural_feasible"] is True

    assert report["eligibility_feasible"] is False

    assert report["feasible"] is False

    print("Eligibility violation correctly detected!")

    # TEST 4: Truck capacity violation

    print("\n--- Capacity Violation Test ---")

    small_truck = replace(
        instance.trucks[0],
        capacity=40.0
    )

    small_truck_instance = replace(
        instance,
        trucks=(small_truck,)
    )

    capacity_validator = FeasibilityValidator(
        small_truck_instance,
        config,
        DistanceMatrix(small_truck_instance)
    )

    report = capacity_validator.validate_solution(
        solution
    )

    assert report["capacity_feasible"] is False

    assert report["feasible"] is False

    print("Capacity violation correctly detected!")

    # TEST 5: Battery violation

    print("\n--- Battery Violation Test ---")

    weak_drone = replace(
        instance.drones[0],
        energy_wh=100.0
    )

    weak_drone_instance = replace(
        instance,
        drones=(weak_drone,)
    )

    battery_validator = FeasibilityValidator(
        weak_drone_instance,
        config,
        DistanceMatrix(weak_drone_instance)
    )

    report = battery_validator.validate_solution(
        solution
    )

    assert report["battery_feasible"] is False

    assert report["feasible"] is False

    print("Battery violation correctly detected!")

    # TEST 6: Customer time violation

    print("\n--- Time Window Violation Test ---")

    tight_customers = tuple(

        replace(customer, time_window=(0.0, 1.0))

        if customer.customer_id == 14

        else customer

        for customer in instance.customers
    )

    tight_instance = replace(
        instance,
        customers=tight_customers
    )

    time_validator = FeasibilityValidator(
        tight_instance,
        config,
        DistanceMatrix(tight_instance)
    )

    report = time_validator.validate_solution(
        solution
    )

    assert report["time_feasible"] is False

    assert report["feasible"] is False

    print("Time violation correctly detected!")

    # TEST 7: Partial solution

    print("\n--- Partial Solution Test ---")

    partial_solution = deepcopy(solution)

    partial_solution.vehicle_pairs[0].truck_route.remove(
        7
    )

    partial_solution.unserved_customers.append(7)

    report = validator.validate_solution(
        partial_solution,
        allow_unserved=True,
        fail_fast=False
    )

    assert report["structural_feasible"] is True

    print("Partial solution structurally accepted!")

    # TEST 8: Reject incomplete final solution

    print("\n--- Incomplete Final Solution Test ---")

    report = validator.validate_solution(
        partial_solution,
        allow_unserved=False
    )

    assert report["structural_feasible"] is False

    assert report["feasible"] is False

    print("Incomplete final solution correctly rejected!")

    # TEST 9: Fail-fast behavior

    print("\n--- Fail Fast Test ---")

    report = capacity_validator.validate_solution(
        solution,
        fail_fast=True
    )

    assert report["capacity_feasible"] is False

    assert report["battery_feasible"] is None

    assert report["time_feasible"] is None

    print("Fail-fast behavior passed!")

    # TEST 10: Complete diagnostics

    print("\n--- Complete Diagnostics Test ---")

    report = capacity_validator.validate_solution(
        solution,
        fail_fast=False
    )

    assert report["capacity_feasible"] is False

    assert report["battery_feasible"] is not None

    assert report["time_feasible"] is not None

    assert report["feasible"] is False

    print("Complete diagnostics passed!")

    # TEST 11: Original solution unchanged

    print("\n--- Original Solution Retest ---")

    report = validator.validate_solution(
        solution,
        fail_fast=False
    )

    assert report["feasible"] is True

    validator.print_report(report)

    print("\nALL FEASIBILITY TESTS PASSED!")
