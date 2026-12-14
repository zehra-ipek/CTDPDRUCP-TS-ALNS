import math


EPS = 1e-9


class DynamicSortieEvaluator:

    def __init__(self, instance, matrix):

        self.instance = instance
        self.matrix = matrix

    def evaluate(
        self,
        drone,
        remaining_customers,
        recovery_node,
        speed,
        truck_arrival_time,
        max_range_km,
        sortie_distance_used=0.0
    ):

        if not drone.airborne:
            raise ValueError("Drone is not airborne")

        if not math.isfinite(speed) or speed <= 0:
            raise ValueError("Invalid speed")

        if recovery_node != drone.recovery_node:
            raise ValueError("Incorrect recovery node")

        if not math.isfinite(truck_arrival_time):
            raise ValueError("Invalid truck arrival time")

        if not math.isfinite(max_range_km) or max_range_km <= 0:
            raise ValueError("Invalid maximum range")

        if (
            not math.isfinite(sortie_distance_used)
            or sortie_distance_used < 0
        ):
            raise ValueError("Invalid sortie distance")

        current_node = drone.current_node
        current_time = drone.current_time
        current_load = drone.current_load

        energy = 0.0
        distance = 0.0
        violations = []

        def energy_required(duration, payload):

            return (
                drone.energy_factor
                * (drone.empty_weight + payload)
                * duration
            )

        # Forecast remaining services.

        for customer_id in remaining_customers:

            customer = self.instance.get_customer(
                customer_id
            )

            leg_distance = self.matrix.drone_distance(
                current_node,
                customer_id
            )

            flight_time = leg_distance / speed

            distance += leg_distance

            energy += energy_required(
                flight_time,
                current_load
            )

            current_time += flight_time

            # Service energy uses arrival payload.

            energy += energy_required(
                customer.service_time,
                current_load
            )

            current_time += customer.service_time

            if customer.is_delivery():

                current_load -= customer.weight

            elif customer.is_pickup():

                current_load += customer.weight

            if current_load < -EPS:

                violations.append(
                    "Missing delivery payload"
                )

            if current_load > drone.capacity + EPS:

                violations.append(
                    "Drone capacity exceeded"
                )

            current_node = customer_id

        # Return flight.

        return_distance = self.matrix.drone_distance(
            current_node,
            recovery_node
        )

        return_time = return_distance / speed

        distance += return_distance

        energy += energy_required(
            return_time,
            current_load
        )

        current_time += return_time

        drone_arrival_time = current_time

        # Drone arrives before truck: hover.

        hover_time = max(
            0.0,
            truck_arrival_time - drone_arrival_time
        )

        hover_energy = energy_required(
            hover_time,
            current_load
        )

        energy += hover_energy

        truck_wait = max(
            0.0,
            drone_arrival_time - truck_arrival_time
        )

        total_sortie_distance = (
            sortie_distance_used + distance
        )

        if energy > drone.remaining_battery + EPS:

            violations.append(
                "Insufficient remaining battery"
            )

        if total_sortie_distance > max_range_km + EPS:

            violations.append(
                "Maximum sortie range exceeded"
            )

        return {
            "feasible": not violations,
            "violations": violations,
            "remaining_customers": list(
                remaining_customers
            ),
            "required_energy": energy,
            "remaining_battery_after": (
                drone.remaining_battery - energy
            ),
            "remaining_distance": distance,
            "total_sortie_distance": total_sortie_distance,
            "final_payload": current_load,
            "drone_arrival_time": drone_arrival_time,
            "hover_time": hover_time,
            "hover_energy": hover_energy,
            "truck_wait": truck_wait,
            "recovery_time": max(
                truck_arrival_time,
                drone_arrival_time
            )
        }

    def find_feasible_truncation(
        self,
        drone,
        remaining_customers,
        recovery_node,
        speed,
        truck_arrival_time,
        max_range_km,
        sortie_distance_used=0.0
    ):

        remaining_customers = list(
            remaining_customers
        )

        # Keep the longest feasible prefix.

        for keep_count in range(
            len(remaining_customers),
            -1,
            -1
        ):

            kept = remaining_customers[:keep_count]

            removed = remaining_customers[keep_count:]

            result = self.evaluate(
                drone=drone,
                remaining_customers=kept,
                recovery_node=recovery_node,
                speed=speed,
                truck_arrival_time=truck_arrival_time,
                max_range_km=max_range_km,
                sortie_distance_used=sortie_distance_used
            )

            if result["feasible"]:

                return {
                    "success": True,
                    "truncated": bool(removed),
                    "kept_customers": kept,
                    "removed_customers": removed,
                    "evaluation": result
                }

        return {
            "success": False,
            "truncated": False,
            "kept_customers": [],
            "removed_customers": [],
            "evaluation": None,
            "reason": "No feasible recovery plan"
        }


if __name__ == "__main__":

    from pathlib import Path
    from copy import deepcopy

    from data_loader import load_instance
    from distance import DistanceMatrix
    from execution_state import DroneExecutionState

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

    matrix = DistanceMatrix(instance)

    evaluator = DynamicSortieEvaluator(
        instance,
        matrix
    )

    drone = DroneExecutionState(
        vehicle_id=1,
        capacity=9.0,
        current_node=4,
        battery_capacity=500.0,
        remaining_battery=500.0
    )

    payload = sum(
        instance.get_customer(c).weight
        for c in [5, 3]
        if instance.get_customer(c).is_delivery()
    )

    drone.launch(
        sortie_index=1,
        launch_node=4,
        recovery_node=8,
        payload=payload,
        launch_time=0.0
    )

    def evaluate(customers, truck_time=0.0, used=0.0):

        return evaluator.evaluate(
            drone=drone,
            remaining_customers=customers,
            recovery_node=8,
            speed=1.0,
            truck_arrival_time=truck_time,
            max_range_km=12.0,
            sortie_distance_used=used
        )

    def truncate(customers, truck_time=0.0):

        return evaluator.find_feasible_truncation(
            drone=drone,
            remaining_customers=customers,
            recovery_node=8,
            speed=1.0,
            truck_arrival_time=truck_time,
            max_range_km=12.0
        )


    print("\n--- Full Sortie Evaluation Test ---")

    result = evaluate([5, 3])

    print(result)

    assert result["feasible"] is True

    assert abs(
        result["required_energy"]
        - 406.58386782989834
    ) < 1e-6

    full_energy = result["required_energy"]

    print("Full sortie evaluation passed!")


    print("\n--- State Protection Test ---")

    previous_state = deepcopy(drone)

    evaluate([5, 3])

    assert drone == previous_state

    print("State protection passed!")


    print("\n--- Direct Recovery Test ---")

    result = evaluate([])

    assert result["feasible"] is True

    assert result["required_energy"] < full_energy

    direct_energy = result["required_energy"]

    print("Direct recovery passed!")


    print("\n--- Hover Energy Test ---")

    result = evaluate([])

    arrival = result["drone_arrival_time"]

    result = evaluate(
        [],
        truck_time=arrival + 5.0
    )

    assert abs(result["hover_time"] - 5.0) < EPS

    expected_hover = (
        drone.energy_factor
        * (drone.empty_weight + drone.current_load)
        * 5.0
    )

    assert abs(
        result["hover_energy"] - expected_hover
    ) < EPS

    print("Hover energy passed!")


    print("\n--- Battery Violation Test ---")

    drone.remaining_battery = 100.0

    result = evaluate([5, 3])

    assert result["feasible"] is False

    assert (
        "Insufficient remaining battery"
        in result["violations"]
    )

    print("Battery violation detected!")


    print("\n--- No Truncation Required Test ---")

    drone.remaining_battery = 500.0

    result = truncate([5, 3])

    assert result["success"] is True
    assert result["truncated"] is False

    assert result["kept_customers"] == [5, 3]

    print("Full sortie preserved!")


    print("\n--- Partial Truncation Test ---")

    one_customer = evaluate([5])

    drone.remaining_battery = (
        one_customer["required_energy"] + full_energy
    ) / 2.0

    result = truncate([5, 3])

    print(result)

    assert result["success"] is True
    assert result["truncated"] is True

    assert result["kept_customers"] == [5]
    assert result["removed_customers"] == [3]

    print("Partial truncation passed!")


    print("\n--- Complete Truncation Test ---")

    drone.remaining_battery = direct_energy + 0.01

    result = truncate([5, 3])

    assert result["success"] is True
    assert result["truncated"] is True

    assert result["kept_customers"] == []

    assert result["removed_customers"] == [5, 3]

    print("Complete truncation passed!")


    print("\n--- Impossible Recovery Test ---")

    drone.remaining_battery = 0.0

    result = truncate([5, 3])

    assert result["success"] is False

    print("Impossible recovery correctly detected!")


    print("\n--- Range Violation Test ---")

    drone.remaining_battery = 500.0

    result = evaluate(
        [5, 3],
        used=11.9
    )

    assert result["feasible"] is False

    assert (
        "Maximum sortie range exceeded"
        in result["violations"]
    )

    print("Range violation detected!")


    print("\n--- Final State Protection Test ---")

    assert drone.airborne is True
    assert drone.current_node == 4
    assert drone.current_time == 0.0

    print("Final state protection passed!")

    print("\nALL DYNAMIC SORTIE TESTS PASSED!")