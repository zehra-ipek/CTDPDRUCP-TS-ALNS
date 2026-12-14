from collections import OrderedDict

from models import Instance, Truck, Drone, Sortie, VehiclePair
from distance import DistanceMatrix
from config import Config


class SynchronizationCalculator:

    def __init__(
        self,
        instance: Instance,
        matrix: DistanceMatrix,
        config: Config
    ):
        self.instance = instance
        self.matrix = matrix
        self.config = config
        self._timeline_cache = OrderedDict()
        self.cache_limit = 256
        self.cache_hits = 0
        self.cache_misses = 0

    # 1. Travel time calculations

    def truck_travel_time(self, i, j, truck: Truck):

        distance = self.matrix.truck_distance(i, j)

        return distance / truck.speed

    def drone_travel_time(self, i, j, drone: Drone):

        distance = self.matrix.drone_distance(i, j)

        return distance / drone.speed

    # 2. Basic waiting calculations

    def calculate_waiting(
        self,
        truck_arrival,
        drone_arrival
    ):

        return {
            "truck_wait": max(
                0.0, drone_arrival - truck_arrival
            ),
            "drone_wait": max(
                0.0, truck_arrival - drone_arrival
            ),
            "sync_time": max(
                truck_arrival, drone_arrival
            )
        }

    # 3. Drone mission duration

    def calculate_sortie_duration(
        self,
        sortie: Sortie,
        drone: Drone
    ):

        flight_time = 0.0
        service_time = 0.0

        current_node = sortie.launch_node

        arrival_times = {}

        for customer_id in sortie.customers:

            customer = self.instance.get_customer(
                customer_id
            )

            flight_time += self.drone_travel_time(
                current_node,
                customer_id,
                drone
            )

            arrival_times[customer_id] = (
                flight_time + service_time
            )

            service_time += customer.service_time

            current_node = customer_id

        flight_time += self.drone_travel_time(
            current_node,
            sortie.recovery_node,
            drone
        )

        return {
            "flight_time": flight_time,
            "service_time": service_time,
            "total_duration": flight_time + service_time,
            "arrival_times": arrival_times
        }

    # 4. Complete drone operation duration

    def calculate_operation_duration(
        self,
        sortie: Sortie,
        drone: Drone,
        hover_time=0.0
    ):

        if hover_time < 0:
            raise ValueError("Negative hover time")

        result = self.calculate_sortie_duration(
            sortie,
            drone
        )

        mission_duration = result["total_duration"]

        airborne_duration = (
            mission_duration + hover_time
        )

        operation_duration = (
            drone.launch_time
            + airborne_duration
            + drone.recovery_time
        )

        return {
            "launch_time": drone.launch_time,
            "flight_time": result["flight_time"],
            "service_time": result["service_time"],
            "mission_duration": mission_duration,
            "hover_time": hover_time,
            "airborne_duration": airborne_duration,
            "recovery_time": drone.recovery_time,
            "operation_duration": operation_duration
        }

    # 5. Truck-only timeline

    def calculate_truck_timeline(
        self,
        truck_route,
        truck: Truck
    ):

        current_time = 0.0
        timeline = []

        depot_id = self.instance.depot.depot_id

        timeline.append({
            "node": truck_route[0],
            "arrival": 0.0,
            "service_time": 0.0,
            "departure": 0.0
        })

        for i, j in zip(
            truck_route,
            truck_route[1:]
        ):

            travel_time = self.truck_travel_time(
                i, j, truck
            )

            arrival = current_time + travel_time

            if j == depot_id:
                service_time = 0.0
            else:
                customer = self.instance.get_customer(j)
                service_time = customer.service_time

            departure = arrival + service_time

            timeline.append({
                "node": j,
                "arrival": arrival,
                "service_time": service_time,
                "departure": departure
            })

            current_time = departure

        return timeline

    # 6. Map sorties to truck route indices

    def build_sortie_maps(self, pair: VehiclePair):

        route = pair.truck_route

        depot_id = self.instance.depot.depot_id

        launch_map = {}
        recovery_map = {}

        intervals = []

        for sortie in pair.sorties:

            if sortie.launch_node == sortie.recovery_node:
                raise ValueError(
                    "Same launch and recovery node"
                )

            if sortie.launch_node == depot_id:
                launch_index = 0
            else:
                launch_index = route.index(
                    sortie.launch_node
                )

            if sortie.recovery_node == depot_id:
                recovery_index = len(route) - 1
            else:
                recovery_index = route.index(
                    sortie.recovery_node
                )

            if launch_index >= recovery_index:
                raise ValueError(
                    "Invalid sortie sequence"
                )

            if launch_index in launch_map:
                raise ValueError(
                    "Multiple launches at same index"
                )

            if recovery_index in recovery_map:
                raise ValueError(
                    "Multiple recoveries at same index"
                )

            launch_map[launch_index] = sortie

            recovery_map[recovery_index] = sortie

            intervals.append(
                (launch_index, recovery_index)
            )

        intervals.sort()

        previous_end = -1

        for start, end in intervals:

            if start < previous_end:
                raise ValueError(
                    "Overlapping drone sorties"
                )

            previous_end = max(previous_end, end)

        return launch_map, recovery_map

    # 7. Advanced synchronized timeline

    @staticmethod
    def _copy_timeline(result):
        return {**result,
                "truck_timeline": [row.copy() for row in result["truck_timeline"]],
                "sortie_timeline": [row.copy() for row in result["sortie_timeline"]],
                "customer_arrivals": result["customer_arrivals"].copy()}

    def clear_timeline_cache(self):
        self._timeline_cache.clear()
        self.cache_hits = self.cache_misses = 0

    def simulate_timeline(self, pair, truck, drone,
                          include_preparation=True, overlap_service=True):
        # Instance and distance matrix must remain fixed during optimization.
        key = (pair.pair_id, tuple(pair.truck_route),
               tuple((s.sortie_index, s.launch_node, s.recovery_node,
                      tuple(s.customers)) for s in pair.sorties),
               truck, drone, include_preparation, overlap_service)
        if self.cache_limit > 0 and key in self._timeline_cache:
            self.cache_hits += 1
            self._timeline_cache.move_to_end(key)
            return self._copy_timeline(self._timeline_cache[key])
        self.cache_misses += 1
        result = self._simulate_timeline_uncached(
            pair, truck, drone, include_preparation, overlap_service)
        if self.cache_limit > 0:
            self._timeline_cache[key] = self._copy_timeline(result)
            while len(self._timeline_cache) > self.cache_limit:
                self._timeline_cache.popitem(last=False)
        return result

    def _simulate_timeline_uncached(
        self,
        pair: VehiclePair,
        truck: Truck,
        drone: Drone,
        include_preparation=True,
        overlap_service=True
    ):

        current_time = 0.0

        depot_id = self.instance.depot.depot_id

        truck_timeline = []
        sortie_timeline = []
        customer_arrivals = {}

        launch_map, recovery_map = (
            self.build_sortie_maps(pair)
        )

        active_sortie = None

        launch_duration = (
            drone.launch_time
            if include_preparation
            else 0.0
        )

        recovery_duration = (
            drone.recovery_time
            if include_preparation
            else 0.0
        )

        for index, node in enumerate(pair.truck_route):

            # Truck travel

            if index > 0:

                previous_node = pair.truck_route[index - 1]

                current_time += self.truck_travel_time(
                    previous_node,
                    node,
                    truck
                )

            arrival = current_time

            # Truck customer service

            service_time = 0.0

            if node != depot_id:

                customer = self.instance.get_customer(node)

                service_time = customer.service_time

                customer_arrivals[node] = arrival

            service_end = arrival + service_time

            operation_end = arrival

            truck_wait = 0.0

            recovery_start = None
            recovery_end = None

            launch_start = None
            launch_end = None

            # Recover active drone

            if index in recovery_map:

                if active_sortie is None:
                    raise ValueError(
                        "No active drone to recover"
                    )

                expected_sortie = recovery_map[index]

                if (
                    active_sortie["sortie_index"]
                    != expected_sortie.sortie_index
                ):
                    raise ValueError(
                        "Incorrect drone recovery"
                    )

                drone_arrival = active_sortie["drone_arrival"]

                recovery_ready = arrival

                if not overlap_service:
                    recovery_ready = service_end

                recovery_start = max(
                    recovery_ready,
                    drone_arrival
                )

                drone_wait = max(
                    0.0,
                    recovery_start - drone_arrival
                )

                truck_wait = max(
                    0.0,
                    drone_arrival - service_end
                )

                recovery_end = (
                    recovery_start + recovery_duration
                )

                active_sortie.update({
                    "truck_wait": truck_wait,
                    "drone_wait": drone_wait,
                    "recovery_time": recovery_start,
                    "recovery_start": recovery_start,
                    "recovery_end": recovery_end,
                    "recovery_preparation": recovery_duration,
                    "airborne_duration": (
                        recovery_start
                        - active_sortie["launch_time"]
                    ),
                    "operation_duration": (
                        recovery_end
                        - active_sortie["launch_start"]
                    )
                })

                sortie_timeline.append(active_sortie)

                active_sortie = None

                operation_end = recovery_end

            # Launch next drone sortie

            if index in launch_map:

                if active_sortie is not None:
                    raise ValueError(
                        "Overlapping drone sorties"
                    )

                sortie = launch_map[index]

                launch_start = max(
                    operation_end,
                    service_end
                )

                launch_end = (
                    launch_start + launch_duration
                )

                result = self.calculate_sortie_duration(
                    sortie,
                    drone
                )

                drone_arrival = (
                    launch_end + result["total_duration"]
                )

                active_sortie = {
                    "sortie_index": sortie.sortie_index,
                    "launch_node": node,
                    "recovery_node": sortie.recovery_node,
                    "launch_index": index,
                    "launch_start": launch_start,
                    "launch_time": launch_end,
                    "launch_preparation": launch_duration,
                    "drone_arrival": drone_arrival,
                    "flight_time": result["flight_time"],
                    "service_time": result["service_time"],
                    "mission_duration": result["total_duration"]
                }

                for customer_id, relative_time in (
                    result["arrival_times"].items()
                ):

                    customer_arrivals[customer_id] = (
                        launch_end + relative_time
                    )

                operation_end = launch_end

            # Truck leaves after all operations finish

            departure = max(
                service_end,
                operation_end
            )

            truck_timeline.append({
                "node": node,
                "route_index": index,
                "arrival": arrival,
                "service_time": service_time,
                "service_end": service_end,
                "truck_wait": truck_wait,
                "launch_start": launch_start,
                "launch_end": launch_end,
                "recovery_start": recovery_start,
                "recovery_end": recovery_end,
                "departure": departure
            })

            current_time = departure

        if active_sortie is not None:
            raise ValueError(
                "Drone was not recovered"
            )

        return {
            "truck_timeline": truck_timeline,
            "sortie_timeline": sortie_timeline,
            "customer_arrivals": customer_arrivals,
            "total_duration": current_time,
            "total_truck_wait": sum(
                item["truck_wait"]
                for item in sortie_timeline
            ),
            "total_drone_wait": sum(
                item["drone_wait"]
                for item in sortie_timeline
            )
        }


# ==================================================
# TESTS
# ==================================================

if __name__ == "__main__":

    from pathlib import Path
    from dataclasses import replace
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

    calculator = SynchronizationCalculator(
        instance,
        matrix,
        config
    )

    pair = solution.vehicle_pairs[0]

    truck = instance.trucks[0]

    drone = instance.drones[0]

    s0, s1, s2 = pair.sorties

    # TEST 1: Operation duration

    print("\n--- Operation Duration Tests ---")

    for sortie in pair.sorties:

        result = calculator.calculate_operation_duration(
            sortie,
            drone
        )

        print(
            "Sortie:", sortie.sortie_index,
            "| Duration:", result["operation_duration"]
        )

        assert abs(
            result["operation_duration"]
            - result["mission_duration"]
            - drone.launch_time
            - drone.recovery_time
        ) < 1e-9

    # TEST 2: Route index mapping

    print("\n--- Route Index Mapping ---")

    launch_map, recovery_map = (
        calculator.build_sortie_maps(pair)
    )

    print("Launch indices:", sorted(launch_map))
    print("Recovery indices:", sorted(recovery_map))

    assert sorted(launch_map) == [4, 6, 8]

    assert sorted(recovery_map) == [5, 7, 9]

    # TEST 3: Advanced timeline

    print("\n--- Advanced Timeline ---")

    result = calculator.simulate_timeline(
        pair,
        truck,
        drone
    )

    for event in result["truck_timeline"]:

        print(
            "Node:", event["node"],
            "| Arrival:", round(event["arrival"], 4),
            "| Departure:", round(event["departure"], 4)
        )

        assert event["departure"] >= event["arrival"]

    print("\n--- Drone Sortie Timeline ---")

    for event in result["sortie_timeline"]:

        print(event)

        assert event["recovery_end"] >= event["drone_arrival"]

        assert event["drone_wait"] >= 0

        assert event["truck_wait"] >= 0

    assert len(result["customer_arrivals"]) == 15

    assert len(result["sortie_timeline"]) == 3

    print("\nTotal duration:", result["total_duration"])

    print("Total truck wait:", result["total_truck_wait"])

    print("Total drone wait:", result["total_drone_wait"])

    # TEST 4: Depot launch

    print("\n--- Depot Launch Test ---")

    depot_launch_pair = replace(
        pair,
        sorties=[
            replace(s0, launch_node=0),
            s1,
            s2
        ]
    )

    result = calculator.simulate_timeline(
        depot_launch_pair,
        truck,
        drone
    )

    assert result["sortie_timeline"][0]["launch_index"] == 0

    assert len(result["sortie_timeline"]) == 3

    print("Depot launch passed!")

    # TEST 5: Depot recovery

    print("\n--- Depot Recovery Test ---")

    depot_recovery_pair = replace(
        pair,
        sorties=[
            s0,
            s1,
            replace(s2, recovery_node=0)
        ]
    )

    result = calculator.simulate_timeline(
        depot_recovery_pair,
        truck,
        drone
    )

    assert result["sortie_timeline"][-1]["recovery_node"] == 0

    print("Depot recovery passed!")

    # TEST 6: Recovery and relaunch

    print("\n--- Recovery and Relaunch Test ---")

    relaunch_pair = replace(
        pair,
        sorties=[
            replace(s0, recovery_node=4),
            s1,
            s2
        ]
    )

    result = calculator.simulate_timeline(
        relaunch_pair,
        truck,
        drone
    )

    first = result["sortie_timeline"][0]

    second = result["sortie_timeline"][1]

    assert second["launch_start"] >= first["recovery_end"]

    print("Recovery and relaunch passed!")

    # TEST 7: Zero preparation time

    print("\n--- Zero Preparation Test ---")

    result = calculator.simulate_timeline(
        pair,
        truck,
        drone,
        include_preparation=False
    )

    for event in result["sortie_timeline"]:

        assert event["launch_preparation"] == 0

        assert event["recovery_preparation"] == 0

    print("Zero preparation passed!")

    # TEST 8: Service overlap comparison

    print("\n--- Service Overlap Comparison ---")

    parallel = calculator.simulate_timeline(
        pair,
        truck,
        drone,
        overlap_service=True
    )

    sequential = calculator.simulate_timeline(
        pair,
        truck,
        drone,
        overlap_service=False
    )

    print(
        "Parallel duration:",
        parallel["total_duration"]
    )

    print(
        "Sequential duration:",
        sequential["total_duration"]
    )

    assert (
        parallel["total_duration"]
        <= sequential["total_duration"] + 1e-9
    )

    # TEST 9: Overlapping sorties

    print("\n--- Invalid Overlap Test ---")

    invalid_pair = replace(
        pair,
        sorties=[
            replace(s0, recovery_node=8),
            s1,
            s2
        ]
    )

    try:

        calculator.simulate_timeline(
            invalid_pair,
            truck,
            drone
        )

    except ValueError as error:

        print("Correctly rejected:", error)

    else:

        raise AssertionError(
            "Overlapping sorties were accepted"
        )

    # TEST 10: Positive hovering

    print("\n--- Positive Hover Test ---")

    result = calculator.simulate_timeline(
        depot_launch_pair,
        truck,
        drone
    )

    assert result["total_drone_wait"] > 0

    print("Drone hover:", result["total_drone_wait"])

    print("\nALL ADVANCED SYNCHRONIZATION TESTS PASSED!")
