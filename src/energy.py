from models import Instance, Sortie, Drone
from distance import DistanceMatrix
from config import Config


class EnergyCalculator:

    def __init__(
        self,
        instance: Instance,
        matrix: DistanceMatrix,
        config: Config
    ):

        self.instance = instance
        self.matrix = matrix

        self.eta = config.get(
            "energy",
            "eta_wh_per_kg_min"
        )

        self.empty_weight = config.get(
            "vehicle",
            "drone_empty_weight"
        )

    def calculate_energy(self, payload, duration):

        return (
            self.eta
            * (self.empty_weight + payload)
            * duration
        )

    def initial_payload(self, sortie: Sortie):

        payload = 0.0

        for customer_id in sortie.customers:

            customer = self.instance.get_customer(
                customer_id
            )

            if customer.is_delivery():
                payload += customer.weight

        return payload

    def flight_energy(
        self, i, j, payload, drone: Drone
    ):

        distance = self.matrix.drone_distance(i, j)

        duration = distance / drone.speed

        return self.calculate_energy(
            payload, duration
        )
    def calculate_hover_energy(
        self, final_payload, hover_time
    ):
        if hover_time < 0:
            raise ValueError(
                "Hover time cannot be negative"
            )

        return self.calculate_energy(
            final_payload,
            hover_time
        )

    def calculate_sortie_energy(
            self,
            sortie: Sortie,
            drone: Drone,
            hover_time=0.0
    ):

        payload = self.initial_payload(sortie)

        flight_energy = 0.0
        service_energy = 0.0

        current_node = sortie.launch_node

        for customer_id in sortie.customers:

            customer = self.instance.get_customer(
                customer_id
            )

            # 1. Flight energy

            flight_energy += self.flight_energy(
                current_node,
                customer_id,
                payload,
                drone
            )

            # 2. Service energy

            service_energy += self.calculate_energy(
                payload,
                customer.service_time
            )

            # 3. Update payload

            if customer.is_pickup():
                payload += customer.weight

            elif customer.is_delivery():
                payload -= customer.weight

            # 4. Update current location

            current_node = customer_id

        # 5. Return flight energy

        flight_energy += self.flight_energy(
            current_node,
            sortie.recovery_node,
            payload,
            drone
        )

        hover_energy = self.calculate_hover_energy(
            payload,
            hover_time
        )

        total_energy = (
                flight_energy
                + service_energy
                + hover_energy
        )

        return {
            "flight_energy": flight_energy,
            "service_energy": service_energy,
            "hover_energy": hover_energy,
            "total_energy": total_energy,
            "final_payload": payload
        }
    def calculate_pair_energy(
        self, pair, drone, timeline_result
    ):

        total_flight = 0.0
        total_service = 0.0
        total_hover = 0.0

        sortie_results = []

        hover_times = {
            event["sortie_index"]: event["drone_wait"]
            for event in timeline_result["sortie_timeline"]
        }

        for sortie in pair.sorties:

            hover_time = hover_times[sortie.sortie_index]

            result = self.calculate_sortie_energy(
                sortie,
                drone,
                hover_time
            )

            total_flight += result["flight_energy"]
            total_service += result["service_energy"]
            total_hover += result["hover_energy"]

            sortie_results.append({
                "sortie_index": sortie.sortie_index,
                **result
            })

        return {
            "flight_energy": total_flight,
            "service_energy": total_service,
            "hover_energy": total_hover,
            "total_energy": (
                total_flight
                + total_service
                + total_hover
            ),
            "sortie_results": sortie_results
        }
if __name__ == "__main__":

    from pathlib import Path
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

    calculator = EnergyCalculator(
        instance, matrix, config
    )

    print("--- Energy Calculator ---")

    print("Energy coefficient:", calculator.eta)
    print("Empty weight:", calculator.empty_weight)

    for pair in solution.vehicle_pairs:

        for sortie in pair.sorties:

            payload = calculator.initial_payload(
                sortie
            )

            print(
                "Sortie:", sortie.get_route(),
                "Initial payload:", round(payload, 2)
            )

    print(
        "Energy test:",
        round(calculator.calculate_energy(5, 10), 2)
    )
    print("\n--- Sortie Energy Results ---")

    total_drone_energy = 0.0

    for pair in solution.vehicle_pairs:

        drone = instance.drones[0]

        for sortie in pair.sorties:

            result = calculator.calculate_sortie_energy(
                sortie, drone
            )

            total_drone_energy += result["total_energy"]

            print("\nSortie:", sortie.get_route())

            print("Flight energy:",
                  round(result["flight_energy"], 6))

            print("Service energy:",
                  round(result["service_energy"], 6))

            print("Total energy:",
                  round(result["total_energy"], 6))

            print("Final payload:",
                  round(result["final_payload"], 6))

            print("Battery feasible:",
                  result["total_energy"] <= drone.energy_wh)

    drone_cost = (
        total_drone_energy
        * config.get("cost", "drone_energy_cost_per_wh")
    )

    print("\n--- Final Results ---")

    print("Total drone energy:",
          round(total_drone_energy, 6))

    print("Total drone cost:",
          round(drone_cost, 9))
    print("\n--- Hover Energy Tests ---")

    print(
        "Test 1 - No waiting:",
        calculator.calculate_hover_energy(7.37, 0)
    )

    print(
        "Test 2 - Waiting 5 minutes:",
        calculator.calculate_hover_energy(7.37, 5)
    )

    print(
        "Test 3 - Empty drone:",
        calculator.calculate_hover_energy(0, 5)
    )

    print(
        "Test 4 - Full payload:",
        calculator.calculate_hover_energy(9, 5)
    )
    from synchronization import SynchronizationCalculator

    sync_calculator = SynchronizationCalculator(
        instance, matrix, config
    )

    print("\n--- Integrated Energy Test ---")

    for pair in solution.vehicle_pairs:

        truck = instance.trucks[0]
        drone = instance.drones[0]

        timeline_result = sync_calculator.simulate_timeline(
            pair, truck, drone
        )

        result = calculator.calculate_pair_energy(
            pair, drone, timeline_result
        )

        print("Flight energy:", result["flight_energy"])
        print("Service energy:", result["service_energy"])
        print("Hover energy:", result["hover_energy"])
        print("Total energy:", result["total_energy"])

        energy_price = config.get(
            "cost",
            "drone_energy_cost_per_wh"
        )

        print(
            "Total drone cost:",
            result["total_energy"] * energy_price
        )