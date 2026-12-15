from collections import OrderedDict
from models import Instance, Sortie, Truck, Drone, VehiclePair


class CapacityValidator:

    EPSILON = 1e-9

    def __init__(self, instance: Instance):
        self.instance = instance

        self._capacity_cache = OrderedDict()
        self.cache_limit = 256
        self.cache_hits = 0
        self.cache_misses = 0

    # 1. Numerical precision

    def normalize_load(self, load):

        if abs(load) < self.EPSILON:

            return 0.0

        return load

    # 2. Initial drone payload

    def calculate_initial_drone_load(
        self,
        sortie: Sortie
    ):

        load = 0.0

        for customer_id in sortie.customers:

            customer = self.instance.get_customer(
                customer_id
            )

            if customer.is_delivery():

                load += customer.weight

        return load

    # 3. Drone capacity validation

    def check_drone_capacity(
        self,
        sortie: Sortie,
        drone: Drone
    ):

        payload = self.calculate_initial_drone_load(
            sortie
        )

        initial_payload = payload

        max_payload = payload

        violations = []

        load_history = []

        def record_load(event, customer_id=None):

            nonlocal max_payload

            max_payload = max(max_payload, payload)

            load_history.append({
                "event": event,
                "customer_id": customer_id,
                "payload": payload
            })

            if payload > drone.capacity + self.EPSILON:

                violations.append({
                    "reason": "Drone capacity exceeded",
                    "event": event,
                    "customer_id": customer_id,
                    "payload": payload,
                    "capacity": drone.capacity
                })

            if payload < -self.EPSILON:

                violations.append({
                    "reason": "Negative drone payload",
                    "event": event,
                    "customer_id": customer_id,
                    "payload": payload
                })

        record_load("initial")

        for customer_id in sortie.customers:

            customer = self.instance.get_customer(
                customer_id
            )

            if customer.is_pickup():

                payload += customer.weight

            elif customer.is_delivery():

                payload -= customer.weight

            payload = self.normalize_load(payload)

            record_load(
                customer.customer_type,
                customer_id
            )

        record_load("recovery")

        return {
            "feasible": len(violations) == 0,
            "initial_payload": initial_payload,
            "final_payload": payload,
            "max_payload": max_payload,
            "load_history": load_history,
            "violations": violations
        }

    # 4. Initial truck load

    def calculate_initial_truck_load(
        self,
        pair: VehiclePair,
        drone_empty_weight
    ):

        depot_id = self.instance.depot.depot_id

        load = drone_empty_weight

        # Truck delivery packages

        for customer_id in pair.truck_route:

            if customer_id == depot_id:

                continue

            customer = self.instance.get_customer(
                customer_id
            )

            if customer.is_delivery():

                load += customer.weight

        # Drone delivery packages

        for sortie in pair.sorties:

            load += self.calculate_initial_drone_load(
                sortie
            )

        return load

    # 5. Truck capacity validation

    def check_truck_capacity(
        self,
        pair: VehiclePair,
        truck: Truck,
        drone: Drone,
        drone_empty_weight,
        timeline_result=None,
        enforce_return_reserve=False
    ):

        depot_id = self.instance.depot.depot_id

        if (
            pair.truck_route == [depot_id, depot_id]
            and not pair.sorties
        ):

            return {
                "feasible": True,
                "initial_payload": 0.0,
                "final_payload": 0.0,
                "max_payload": 0.0,
                "load_history": [],
                "violations": []
            }

        payload = self.calculate_initial_truck_load(
            pair,
            drone_empty_weight
        )

        initial_payload = payload

        max_payload = payload

        violations = []

        load_history = []

        drone_results = {}

        launch_map = {}

        recovery_map = {}

        active_sortie = None

        for sortie in pair.sorties:

            drone_results[sortie.sortie_index] = (
                self.check_drone_capacity(
                    sortie,
                    drone
                )
            )

            launch_index = (
                0
                if sortie.launch_node == depot_id
                else pair.truck_route.index(
                    sortie.launch_node
                )
            )

            recovery_index = (
                len(pair.truck_route) - 1
                if sortie.recovery_node == depot_id
                else pair.truck_route.index(
                    sortie.recovery_node
                )
            )

            launch_map[launch_index] = sortie

            recovery_map[recovery_index] = sortie

        # Record load after each event

        def record_load(
            event,
            node=None,
            event_time=None
        ):

            nonlocal max_payload

            max_payload = max(
                max_payload,
                payload
            )

            reserved_load = 0.0

            if active_sortie is not None:

                result = drone_results[
                    active_sortie.sortie_index
                ]

                reserved_load = (
                    drone_empty_weight
                    + result["final_payload"]
                )

            projected_load = (
                payload + reserved_load
            )

            load_history.append({
                "event": event,
                "node": node,
                "time": event_time,
                "payload": payload,
                "reserved_load": reserved_load,
                "projected_load": projected_load
            })

            if payload > truck.capacity + self.EPSILON:

                violations.append({
                    "reason": "Truck capacity exceeded",
                    "event": event,
                    "node": node,
                    "payload": payload,
                    "capacity": truck.capacity
                })

            if payload < -self.EPSILON:

                violations.append({
                    "reason": "Negative truck payload",
                    "event": event,
                    "node": node,
                    "payload": payload
                })

            if (
                enforce_return_reserve
                and active_sortie is not None
                and projected_load
                > truck.capacity + self.EPSILON
            ):

                violations.append({
                    "reason": "Insufficient drone return reserve",
                    "event": event,
                    "node": node,
                    "projected_load": projected_load,
                    "capacity": truck.capacity
                })

        record_load("initial", depot_id, 0.0)

        # 6. Build chronological capacity events

        for index, node in enumerate(pair.truck_route):

            events = []

            if timeline_result is not None:

                timeline = timeline_result[
                    "truck_timeline"
                ][index]

                if node != depot_id:

                    events.append((
                        timeline["service_end"],
                        0,
                        "service"
                    ))

                if index in recovery_map:

                    events.append((
                        timeline["recovery_end"],
                        1,
                        "recovery"
                    ))

                if index in launch_map:

                    events.append((
                        timeline["launch_end"],
                        2,
                        "launch"
                    ))

            else:

                # Compatibility with previous version

                if node != depot_id:

                    events.append((0.0, 0, "service"))

                if index in recovery_map:

                    events.append((0.0, 1, "recovery"))

                if index in launch_map:

                    events.append((0.0, 2, "launch"))

            events.sort()

            # 7. Execute capacity events

            for event_time, _, event in events:

                if event == "service":

                    customer = self.instance.get_customer(
                        node
                    )

                    if customer.is_pickup():

                        payload += customer.weight

                    elif customer.is_delivery():

                        payload -= customer.weight

                elif event == "recovery":

                    sortie = recovery_map[index]

                    if active_sortie is None:

                        raise ValueError(
                            "No active drone to recover"
                        )

                    if (
                        active_sortie.sortie_index
                        != sortie.sortie_index
                    ):

                        raise ValueError(
                            "Incorrect drone recovery"
                        )

                    result = drone_results[
                        sortie.sortie_index
                    ]

                    payload += (
                        drone_empty_weight
                        + result["final_payload"]
                    )

                    active_sortie = None

                elif event == "launch":

                    if active_sortie is not None:

                        raise ValueError(
                            "Overlapping drone sorties"
                        )

                    sortie = launch_map[index]

                    result = drone_results[
                        sortie.sortie_index
                    ]

                    payload -= (
                        drone_empty_weight
                        + result["initial_payload"]
                    )

                    active_sortie = sortie

                payload = self.normalize_load(payload)

                record_load(
                    event,
                    node,
                    event_time
                )

        if active_sortie is not None:

            raise ValueError(
                "Drone was not recovered"
            )

        return {
            "feasible": len(violations) == 0,
            "initial_payload": initial_payload,
            "final_payload": payload,
            "max_payload": max_payload,
            "load_history": load_history,
            "violations": violations
        }

    @staticmethod
    def _copy_load_result(result):
        return {
            **result,
            "load_history": [
                row.copy()
                for row in result["load_history"]
            ],
            "violations": [
                row.copy()
                for row in result["violations"]
            ]
        }

    @staticmethod
    def _copy_capacity_result(result):
        return {
            **result,
            "truck_result": (
                CapacityValidator._copy_load_result(
                    result["truck_result"]
                )
            ),
            "drone_results": [
                CapacityValidator._copy_load_result(row)
                for row in result["drone_results"]
            ],
            "violations": [
                row.copy()
                for row in result["violations"]
            ]
        }

    def check_pair_capacity(
            self,
            pair,
            truck,
            drone,
            drone_empty_weight,
            timeline_result=None,
            enforce_return_reserve=False
    ):

        timeline_key = None

        if timeline_result is not None:
            timeline_key = tuple(
                (
                    row.get("service_end"),
                    row.get("recovery_end"),
                    row.get("launch_end")
                )
                for row in timeline_result["truck_timeline"]
            )

        key = (
            pair.pair_id,
            tuple(pair.truck_route),
            tuple(
                (
                    s.sortie_index,
                    s.launch_node,
                    s.recovery_node,
                    tuple(s.customers)
                )
                for s in pair.sorties
            ),
            truck,
            drone,
            drone_empty_weight,
            timeline_key,
            enforce_return_reserve
        )

        if self.cache_limit > 0 and key in self._capacity_cache:
            self.cache_hits += 1
            self._capacity_cache.move_to_end(key)

            return self._copy_capacity_result(
                self._capacity_cache[key]
            )

        self.cache_misses += 1

        result = self._check_pair_capacity_uncached(
            pair,
            truck,
            drone,
            drone_empty_weight,
            timeline_result,
            enforce_return_reserve
        )

        if self.cache_limit > 0:

            self._capacity_cache[key] = (
                self._copy_capacity_result(result)
            )

            while len(self._capacity_cache) > self.cache_limit:
                self._capacity_cache.popitem(last=False)

        return result

    # 8. Integrated vehicle pair validation

    def _check_pair_capacity_uncached(
        self,
        pair,
        truck,
        drone,
        drone_empty_weight,
        timeline_result=None,
        enforce_return_reserve=False
    ):

        drone_results = []

        violations = []

        for sortie in pair.sorties:

            result = self.check_drone_capacity(
                sortie,
                drone
            )

            drone_results.append({
                "sortie_index": sortie.sortie_index,
                **result
            })

            for violation in result["violations"]:

                violations.append({
                    **violation,
                    "vehicle": "drone",
                    "sortie_index": sortie.sortie_index
                })

        truck_result = self.check_truck_capacity(
            pair,
            truck,
            drone,
            drone_empty_weight,
            timeline_result,
            enforce_return_reserve
        )

        for violation in truck_result["violations"]:

            violations.append({
                **violation,
                "vehicle": "truck"
            })

        return {
            "feasible": len(violations) == 0,
            "pair_id": pair.pair_id,
            "truck_result": truck_result,
            "drone_results": drone_results,
            "violation_count": len(violations),
            "violations": violations
        }

    # 9. Integrated solution validation

    def check_solution_capacity(
        self,
        solution,
        drone_empty_weight,
        timelines=None,
        enforce_return_reserve=False
    ):

        truck_map = {
            truck.truck_id: truck
            for truck in self.instance.trucks
        }

        drone_map = {
            drone.drone_id: drone
            for drone in self.instance.drones
        }

        pair_results = []

        violations = []

        for pair in solution.vehicle_pairs:

            truck = truck_map.get(pair.pair_id)

            drone = drone_map.get(pair.pair_id)

            if truck is None or drone is None:

                violations.append({
                    "reason": "Vehicle pair not found",
                    "pair_id": pair.pair_id
                })

                continue

            timeline_result = None

            if timelines is not None:

                timeline_result = timelines[pair.pair_id]

            result = self.check_pair_capacity(
                pair,
                truck,
                drone,
                drone_empty_weight,
                timeline_result,
                enforce_return_reserve
            )

            pair_results.append(result)

            for violation in result["violations"]:

                violations.append({
                    **violation,
                    "pair_id": pair.pair_id
                })

        return {
            "feasible": len(violations) == 0,
            "pair_results": pair_results,
            "violation_count": len(violations),
            "violations": violations
        }


# ==================================================
# TESTS
# ==================================================

if __name__ == "__main__":

    from pathlib import Path
    from dataclasses import replace

    from config import Config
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

    validator = CapacityValidator(instance)

    pair = solution.vehicle_pairs[0]

    truck = instance.trucks[0]

    drone = instance.drones[0]

    empty_weight = config.get(
        "vehicle",
        "drone_empty_weight"
    )

    timeline = synchronization.simulate_timeline(
        pair,
        truck,
        drone
    )

    # TEST 1: Reference drone capacity

    print("\n--- Drone Capacity Tests ---")

    for sortie in pair.sorties:

        result = validator.check_drone_capacity(
            sortie,
            drone
        )

        print(
            "Sortie:", sortie.sortie_index,
            "| Initial:", result["initial_payload"],
            "| Final:", result["final_payload"],
            "| Maximum:", result["max_payload"],
            "| Feasible:", result["feasible"]
        )

        assert result["feasible"] is True

    # TEST 2: Drone overload

    print("\n--- Drone Overload Test ---")

    invalid_sortie = replace(
        pair.sorties[0],
        customers=[14, 12]
    )

    result = validator.check_drone_capacity(
        invalid_sortie,
        drone
    )

    assert result["feasible"] is False

    assert abs(result["max_payload"] - 15.33) < 1e-9

    print("Maximum payload:", result["max_payload"])
    print("Drone overload correctly detected!")

    # TEST 3: Chronological truck capacity

    print("\n--- Advanced Truck Capacity Test ---")

    result = validator.check_truck_capacity(
        pair,
        truck,
        drone,
        empty_weight,
        timeline
    )

    for event in result["load_history"]:

        print(event)

    print("\nInitial:", result["initial_payload"])
    print("Final:", result["final_payload"])
    print("Maximum:", result["max_payload"])
    print("Feasible:", result["feasible"])

    assert result["feasible"] is True

    assert abs(result["initial_payload"] - 42.29) < 1e-9

    assert abs(result["final_payload"] - 53.39) < 1e-9

    # TEST 4: Truck overload

    print("\n--- Truck Overload Test ---")

    small_truck = replace(
        truck,
        capacity=40.0
    )

    result = validator.check_truck_capacity(
        pair,
        small_truck,
        drone,
        empty_weight,
        timeline
    )

    assert result["feasible"] is False

    print("Truck overload correctly detected!")

    # TEST 5: Capacity boundary

    print("\n--- Truck Capacity Boundary Test ---")

    reference = validator.check_truck_capacity(
        pair,
        truck,
        drone,
        empty_weight,
        timeline
    )

    boundary_truck = replace(
        truck,
        capacity=reference["max_payload"]
    )

    result = validator.check_truck_capacity(
        pair,
        boundary_truck,
        drone,
        empty_weight,
        timeline
    )

    assert result["feasible"] is True

    print("Exact capacity boundary passed!")

    # TEST 6: Return reserve

    print("\n--- Return Reserve Test ---")

    result = validator.check_truck_capacity(
        pair,
        truck,
        drone,
        empty_weight,
        timeline,
        enforce_return_reserve=True
    )

    assert result["feasible"] is True

    print("Return reserve passed!")

    # TEST 7: Integrated pair capacity

    print("\n--- Integrated Pair Capacity ---")

    result = validator.check_pair_capacity(
        pair,
        truck,
        drone,
        empty_weight,
        timeline
    )

    assert result["feasible"] is True

    assert result["violation_count"] == 0

    print("Integrated pair capacity passed!")

    # TEST 8: Integrated solution capacity

    print("\n--- Integrated Solution Capacity ---")

    timelines = {
        pair.pair_id: timeline
    }

    result = validator.check_solution_capacity(
        solution,
        empty_weight,
        timelines
    )

    assert result["feasible"] is True

    assert result["violation_count"] == 0

    print("Integrated solution capacity passed!")

    # TEST 9: Invalid vehicle pair

    print("\n--- Invalid Vehicle Pair Test ---")

    invalid_solution = replace(
        solution,
        vehicle_pairs=[
            replace(pair, pair_id=999)
        ]
    )

    result = validator.check_solution_capacity(
        invalid_solution,
        empty_weight
    )

    assert result["feasible"] is False

    print("Invalid vehicle pair correctly rejected!")

    # TEST 10: Unused vehicle pair

    print("\n--- Unused Vehicle Pair Test ---")

    unused_pair = replace(
        pair,
        truck_route=[0, 0],
        sorties=[]
    )

    result = validator.check_pair_capacity(
        unused_pair,
        truck,
        drone,
        empty_weight
    )

    assert result["feasible"] is True

    assert result["truck_result"]["initial_payload"] == 0

    print("Unused vehicle pair passed!")

    print("\nALL ADVANCED CAPACITY TESTS PASSED!")
