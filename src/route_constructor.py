from time_budget import check_active_budget
from copy import deepcopy
from dataclasses import replace

from models import Instance, Solution, VehiclePair
from config import Config
from distance import DistanceMatrix
from feasibility import FeasibilityValidator
from clustering import CustomerClustering


class TruckRouteConstructor:

    EPSILON = 1e-9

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

        self.depot_id = instance.depot.depot_id

        self.customer_ids = {
            customer.customer_id
            for customer in instance.customers
        }

        self.pair_ids = list(
            range(
                1,
                instance.vehicle_pair_count + 1
            )
        )

        self.evaluation_count = 0
        self.time_budget = None

    # 1. Create an empty solution

    def create_empty_solution(self):

        vehicle_pairs = [

            VehiclePair(
                pair_id=pair_id,
                truck_route=[
                    self.depot_id,
                    self.depot_id
                ],
                sorties=[]
            )

            for pair_id in self.pair_ids
        ]

        return Solution(
            vehicle_pairs=vehicle_pairs,
            unserved_customers=sorted(
                self.customer_ids
            )
        )

    # 2. Find vehicle pair

    def get_pair(self, solution, pair_id):

        for pair in solution.vehicle_pairs:

            check_active_budget()
            if pair.pair_id == pair_id:

                return pair

        raise KeyError(
            f"Vehicle pair {pair_id} not found"
        )

    # 3. Calculate incremental distance

    def calculate_insertion_cost(
        self,
        route,
        customer_id,
        position
    ):

        if not 1 <= position < len(route):

            raise ValueError(
                "Invalid insertion position"
            )

        previous_node = route[position - 1]

        next_node = route[position]

        added_distance = (
            self.matrix.truck_distance(
                previous_node,
                customer_id
            )

            + self.matrix.truck_distance(
                customer_id,
                next_node
            )

            - self.matrix.truck_distance(
                previous_node,
                next_node
            )
        )

        return added_distance

    # 4. Create candidate solution

    def create_insertion_candidate(
        self,
        solution,
        pair_id,
        customer_id,
        position
    ):

        check_active_budget()
        if customer_id not in solution.unserved_customers:

            raise ValueError(
                "Customer already assigned"
            )

        candidate = deepcopy(solution)

        pair = self.get_pair(
            candidate,
            pair_id
        )

        if not 1 <= position < len(pair.truck_route):

            raise ValueError(
                "Invalid insertion position"
            )

        pair.truck_route.insert(
            position,
            customer_id
        )

        candidate.unserved_customers.remove(
            customer_id
        )

        return candidate

    # 5. Validate candidate solution

    def is_feasible(self, solution):

        check_active_budget()
        self.check_budget()
        self.evaluation_count += 1

        result = self.validator.validate_solution(
            solution,
            allow_unserved=True,
            fail_fast=True
        )

        return result["feasible"]

    # 6. Find best position for one customer

    def find_best_insertion(
        self,
        solution,
        pair_id,
        customer_id
    ):

        if customer_id not in solution.unserved_customers:

            return None

        pair = self.get_pair(
            solution,
            pair_id
        )

        positions = []

        for position in range(
            1,
            len(pair.truck_route)
        ):

            check_active_budget()
            self.check_budget()
            cost = self.calculate_insertion_cost(
                pair.truck_route,
                customer_id,
                position
            )

            positions.append(
                (cost, position)
            )

        # Cheapest positions first

        positions.sort()

        for cost, position in positions:

            check_active_budget()
            self.check_budget()
            candidate = (
                self.create_insertion_candidate(
                    solution,
                    pair_id,
                    customer_id,
                    position
                )
            )

            if self.is_feasible(candidate):

                return {
                    "customer_id": customer_id,
                    "pair_id": pair_id,
                    "position": position,
                    "insertion_cost": cost,
                    "solution": candidate
                }

        return None

    # 7. Find cheapest feasible customer insertion

    def find_cheapest_insertion(
        self,
        solution,
        pair_id,
        customer_ids
    ):

        pair = self.get_pair(
            solution,
            pair_id
        )

        candidates = []

        for customer_id in sorted(customer_ids):

            check_active_budget()
            self.check_budget()
            if customer_id not in solution.unserved_customers:

                continue

            for position in range(
                1,
                len(pair.truck_route)
            ):

                check_active_budget()
                self.check_budget()
                cost = self.calculate_insertion_cost(
                    pair.truck_route,
                    customer_id,
                    position
                )

                candidates.append((
                    cost,
                    customer_id,
                    position
                ))

        # Rank all insertions by incremental distance

        candidates.sort()

        for cost, customer_id, position in candidates:

            check_active_budget()
            self.check_budget()
            candidate = (
                self.create_insertion_candidate(
                    solution,
                    pair_id,
                    customer_id,
                    position
                )
            )

            if self.is_feasible(candidate):

                return {
                    "customer_id": customer_id,
                    "pair_id": pair_id,
                    "position": position,
                    "insertion_cost": cost,
                    "solution": candidate
                }

        return None

    # 8. Construct truck route for one cluster

    def construct_cluster_route(
        self,
        solution,
        pair_id,
        customer_ids
    ):

        current_solution = deepcopy(solution)

        remaining = set(customer_ids).intersection(
            current_solution.unserved_customers
        )

        insertion_history = []

        while remaining:

            check_active_budget()
            self.check_budget()
            best = self.find_cheapest_insertion(
                current_solution,
                pair_id,
                remaining
            )

            if best is None:

                break

            current_solution = best["solution"]

            customer_id = best["customer_id"]

            remaining.remove(customer_id)

            insertion_history.append({
                "customer_id": customer_id,
                "pair_id": pair_id,
                "position": best["position"],
                "insertion_cost": best[
                    "insertion_cost"
                ]
            })

        pair = self.get_pair(
            current_solution,
            pair_id
        )

        return {
            "solution": current_solution,
            "pair_id": pair_id,
            "truck_route": list(pair.truck_route),
            "inserted_customers": [
                item["customer_id"]
                for item in insertion_history
            ],
            "skipped_customers": sorted(remaining),
            "insertion_history": insertion_history
        }

    # 9. Validate cluster partition

    def validate_clusters(self, clusters):

        if set(clusters) != set(self.pair_ids):

            raise ValueError(
                "Invalid cluster pair IDs"
            )

        assigned = [

            customer_id

            for customer_ids in clusters.values()

            for customer_id in customer_ids
        ]

        if set(assigned) != self.customer_ids:

            raise ValueError(
                "Missing or unknown customers"
            )

        if len(assigned) != len(self.customer_ids):

            raise ValueError(
                "Duplicate cluster assignment"
            )

    # 10. Construct all truck routes

    def check_budget(self):
        if self.time_budget is not None:
            self.time_budget.check()

    def construct(self, clusters, time_budget=None):
        previous_budget = self.time_budget
        self.time_budget = time_budget
        try:
            return self._construct_impl(clusters)
        finally:
            self.time_budget = previous_budget

    def _construct_impl(self, clusters):
        self.check_budget()
        self.validate_clusters(clusters)

        self.evaluation_count = 0

        current_solution = (
            self.create_empty_solution()
        )

        cluster_results = []

        for pair_id in self.pair_ids:

            check_active_budget()
            self.check_budget()
            result = self.construct_cluster_route(
                current_solution,
                pair_id,
                clusters[pair_id]
            )

            current_solution = result["solution"]

            cluster_results.append({

                key: value

                for key, value in result.items()

                if key != "solution"
            })

        self.check_budget()
        validation = self.validator.validate_solution(
            current_solution,
            allow_unserved=True,
            fail_fast=False
        )

        total_distance = sum(

            self.matrix.truck_route_distance(
                pair.truck_route
            )

            for pair in current_solution.vehicle_pairs
        )

        complete = (
            len(current_solution.unserved_customers)
            == 0
        )

        return {
            "solution": current_solution,
            "feasible": validation["feasible"],
            "complete": complete,
            "cluster_results": cluster_results,
            "total_distance": total_distance,
            "assigned_count": (
                len(self.customer_ids)
                - len(
                    current_solution.unserved_customers
                )
            ),
            "skipped_customers": list(
                current_solution.unserved_customers
            ),
            "evaluation_count": self.evaluation_count,
            "validation": validation
        }

    # 11. Print report

    def print_report(self, result):

        print("\n" + "=" * 50)

        print("TRUCK ROUTE CONSTRUCTION REPORT")

        print("=" * 50)

        print("Feasible:", result["feasible"])

        print("Complete:", result["complete"])

        print(
            "Assigned customers:",
            result["assigned_count"]
        )

        print(
            "Skipped customers:",
            result["skipped_customers"]
        )

        print(
            "Total distance:",
            round(result["total_distance"], 6),
            "km"
        )

        print(
            "Candidate evaluations:",
            result["evaluation_count"]
        )

        for pair in result["solution"].vehicle_pairs:

            print("\nPair:", pair.pair_id)

            print(
                "Route:",
                " -> ".join(
                    map(str, pair.truck_route)
                )
            )

            print(
                "Distance:",
                round(
                    self.matrix.truck_route_distance(
                        pair.truck_route
                    ),
                    6
                ),
                "km"
            )

        print("=" * 50)


# ==================================================
# TESTS
# ==================================================

if __name__ == "__main__":

    from pathlib import Path

    from data_loader import load_instance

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

    constructor = TruckRouteConstructor(
        instance,
        config,
        matrix
    )

    # TEST 1: Empty solution

    print("\n--- Empty Solution Test ---")

    empty = constructor.create_empty_solution()

    assert len(empty.vehicle_pairs) == 1

    assert empty.vehicle_pairs[0].truck_route == [0, 0]

    assert len(empty.unserved_customers) == 15

    assert constructor.is_feasible(empty)

    print("Empty solution passed!")

    # TEST 2: Insertion cost

    print("\n--- Insertion Cost Test ---")

    cost = constructor.calculate_insertion_cost(
        [0, 0],
        1,
        1
    )

    expected = (
        2 * matrix.truck_distance(0, 1)
    )

    assert abs(cost - expected) < 1e-9

    print("Insertion cost:", cost)

    print("Insertion cost passed!")

    # TEST 3: Candidate creation

    print("\n--- Candidate Creation Test ---")

    candidate = constructor.create_insertion_candidate(
        empty,
        1,
        1,
        1
    )

    assert (
        candidate.vehicle_pairs[0].truck_route
        == [0, 1, 0]
    )

    assert 1 not in candidate.unserved_customers

    assert len(candidate.unserved_customers) == 14

    assert empty.vehicle_pairs[0].truck_route == [0, 0]

    assert len(empty.unserved_customers) == 15

    print("Candidate creation passed!")

    # TEST 4: Best insertion

    print("\n--- Best Insertion Test ---")

    best = constructor.find_best_insertion(
        empty,
        1,
        1
    )

    assert best is not None

    assert best["position"] == 1

    assert constructor.is_feasible(
        best["solution"]
    )

    print("Best insertion passed!")

    # TEST 5: Cheapest insertion

    print("\n--- Cheapest Insertion Test ---")

    best = constructor.find_cheapest_insertion(
        empty,
        1,
        range(1, 16)
    )

    assert best is not None

    expected_customer = min(

        range(1, 16),

        key=lambda customer_id: (
            matrix.truck_distance(
                0,
                customer_id
            ),
            customer_id
        )
    )

    assert best["customer_id"] == expected_customer

    print(
        "First inserted customer:",
        best["customer_id"]
    )

    print("Cheapest insertion passed!")

    # TEST 6: Full clustering and construction

    print("\n--- Full Route Construction Test ---")

    clustering = CustomerClustering(
        instance,
        config,
        seed=0
    )

    cluster_result = clustering.run()

    assert cluster_result["partition_valid"]

    result = constructor.construct(
        cluster_result["clusters"]
    )

    constructor.print_report(result)

    assert result["feasible"] is True

    assert result["complete"] is True

    assert result["assigned_count"] == 15

    assert result["skipped_customers"] == []

    route = result["solution"].vehicle_pairs[0].truck_route

    assert route[0] == 0

    assert route[-1] == 0

    assert len(route) == 17

    assert set(route[1:-1]) == set(range(1, 16))

    assert len(set(route[1:-1])) == 15

    print("Full route construction passed!")

    # TEST 7: Full solution feasibility

    print("\n--- Final Feasibility Test ---")

    validation = constructor.validator.validate_solution(
        result["solution"],
        allow_unserved=False,
        fail_fast=False
    )

    constructor.validator.print_report(
        validation
    )

    assert validation["feasible"] is True

    print("Final feasibility passed!")

    # TEST 8: Insufficient truck capacity

    print("\n--- Capacity Restriction Test ---")

    small_instance = replace(
        instance,
        trucks=(
            replace(
                instance.trucks[0],
                capacity=20.0
            ),
        )
    )

    small_constructor = TruckRouteConstructor(
        small_instance,
        config,
        DistanceMatrix(small_instance)
    )

    small_result = small_constructor.construct(
        cluster_result["clusters"]
    )

    assert small_result["feasible"] is True

    assert small_result["complete"] is False

    assert len(
        small_result["skipped_customers"]
    ) > 0

    print(
        "Skipped customers:",
        small_result["skipped_customers"]
    )

    print("Capacity restriction passed!")

    # TEST 9: Multiple vehicle pairs

    print("\n--- Multiple Vehicle Pairs Test ---")

    multi_instance = replace(
        instance,
        vehicle_pair_count=3,
        trucks=tuple(

            replace(
                instance.trucks[0],
                truck_id=i
            )

            for i in range(1, 4)
        ),
        drones=tuple(

            replace(
                instance.drones[0],
                drone_id=i
            )

            for i in range(1, 4)
        )
    )

    multi_clustering = CustomerClustering(
        multi_instance,
        config,
        seed=0
    )

    multi_clusters = multi_clustering.run()

    multi_constructor = TruckRouteConstructor(
        multi_instance,
        config,
        DistanceMatrix(multi_instance)
    )

    multi_result = multi_constructor.construct(
        multi_clusters["clusters"]
    )

    multi_constructor.print_report(
        multi_result
    )

    assert multi_result["feasible"] is True

    assert multi_result["complete"] is True

    assert multi_result["assigned_count"] == 15

    assert len(
        multi_result["solution"].vehicle_pairs
    ) == 3

    print("Multiple vehicle pairs passed!")

    # TEST 10: Invalid cluster assignment

    print("\n--- Invalid Cluster Test ---")

    try:

        constructor.construct({
            1: [1, 2, 3]
        })

    except ValueError:

        print(
            "Invalid cluster correctly rejected!"
        )

    else:

        raise AssertionError(
            "Invalid cluster was accepted"
        )

    # TEST 11: Reproducibility

    print("\n--- Reproducibility Test ---")

    repeated = constructor.construct(
        cluster_result["clusters"]
    )

    assert (
        repeated["solution"].vehicle_pairs[0].truck_route
        == result["solution"].vehicle_pairs[0].truck_route
    )

    assert abs(
        repeated["total_distance"]
        - result["total_distance"]
    ) < 1e-9

    print("Reproducibility passed!")

    print("\nALL TRUCK ROUTE CONSTRUCTION TESTS PASSED!")
