from models import Sortie, Drone
from distance import DistanceMatrix
from energy import EnergyCalculator


class BatteryValidator:

    def __init__(
        self,
        matrix: DistanceMatrix,
        energy_calculator: EnergyCalculator
    ):

        self.matrix = matrix
        self.energy_calculator = energy_calculator

    def check_sortie(
        self,
        sortie: Sortie,
        drone: Drone,
        hover_time=0.0
    ):

        violations = []

        # 1. Calculate total flight distance

        route = sortie.get_route()

        total_distance = (
            self.matrix.drone_route_distance(route)
        )

        # 2. Calculate total energy consumption

        energy_result = (
            self.energy_calculator.calculate_sortie_energy(
                sortie,
                drone,
                hover_time
            )
        )

        total_energy = energy_result["total_energy"]

        # 3. Check battery constraint

        battery_feasible = (
            total_energy <= drone.energy_wh + 1e-9
        )

        if not battery_feasible:

            violations.append({
                "reason": "Battery capacity exceeded",
                "required": total_energy,
                "limit": drone.energy_wh
            })

        # 4. Check range constraint

        range_feasible = (
            total_distance <= drone.max_range_km + 1e-9
        )

        if not range_feasible:

            violations.append({
                "reason": "Drone range exceeded",
                "required": total_distance,
                "limit": drone.max_range_km
            })

        return {
            "feasible": battery_feasible and range_feasible,
            "battery_feasible": battery_feasible,
            "range_feasible": range_feasible,
            "total_energy": total_energy,
            "total_distance": total_distance,
            "remaining_battery": (
                drone.energy_wh - total_energy
            ),
            "violations": violations
        }
if __name__ == "__main__":

    from pathlib import Path
    from config import Config
    from data_loader import load_instance, load_solution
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

    energy_calculator = EnergyCalculator(
        instance, matrix, config
    )

    sync_calculator = SynchronizationCalculator(
        instance, matrix, config
    )

    validator = BatteryValidator(
        matrix, energy_calculator
    )

    print("--- Battery & Range Tests ---")

    for pair in solution.vehicle_pairs:

        truck = instance.trucks[0]
        drone = instance.drones[0]

        timeline = sync_calculator.simulate_timeline(
            pair, truck, drone
        )

        hover_times = {
            event["sortie_index"]: event["drone_wait"]
            for event in timeline["sortie_timeline"]
        }

        for sortie in pair.sorties:

            result = validator.check_sortie(
                sortie,
                drone,
                hover_times[sortie.sortie_index]
            )

            print("\nSortie:", sortie.get_route())

            print("Feasible:", result["feasible"])

            print(
                "Battery feasible:",
                result["battery_feasible"]
            )

            print(
                "Range feasible:",
                result["range_feasible"]
            )

            print(
                "Total energy:",
                round(result["total_energy"], 4)
            )

            print(
                "Total distance:",
                round(result["total_distance"], 4)
            )

            print(
                "Remaining battery:",
                round(result["remaining_battery"], 4)
            )

            print("Violations:", result["violations"])
    from dataclasses import replace

    print("\n--- Battery & Range Negative Tests ---")

    pair = solution.vehicle_pairs[0]
    sortie = pair.sorties[0]
    original_drone = instance.drones[0]

    baseline = validator.check_sortie(
        sortie,
        original_drone
    )

    test_cases = [
        ("Normal flight", 500, 12, True, True),
        ("Low battery", 100, 12, False, True),
        ("Low range", 500, 1, True, False),
        ("Both violations", 100, 1, False, False),
        (
            "Boundary test",
            baseline["total_energy"],
            baseline["total_distance"],
            True,
            True
        )
    ]

    for name, battery, max_range, exp_battery, exp_range in test_cases:

        test_drone = replace(
            original_drone,
            energy_wh=battery,
            max_range_km=max_range
        )

        result = validator.check_sortie(
            sortie,
            test_drone
        )

        print("\nTest:", name)
        print("Battery feasible:", result["battery_feasible"])
        print("Range feasible:", result["range_feasible"])
        print("Feasible:", result["feasible"])
        print("Violations:", result["violations"])

        assert result["battery_feasible"] == exp_battery
        assert result["range_feasible"] == exp_range
        assert result["feasible"] == (exp_battery and exp_range)

    print("\nAll battery and range tests passed!")
    print("\n--- Hover Energy Negative Test ---")

    result = validator.check_sortie(
        sortie,
        original_drone,
        hover_time=20
    )

    print("Hover time: 20 minutes")
    print("Total energy:", result["total_energy"])
    print("Battery feasible:", result["battery_feasible"])
    print("Range feasible:", result["range_feasible"])
    print("Feasible:", result["feasible"])
    print("Violations:", result["violations"])

    assert result["battery_feasible"] is False
    assert result["range_feasible"] is True
    assert result["feasible"] is False

    print("Hover energy test passed!")