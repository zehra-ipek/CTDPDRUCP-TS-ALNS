from time_budget import check_active_budget
from copy import deepcopy

from models import Instance, Solution, Sortie
from config import Config
from distance import DistanceMatrix
from objective import ObjectiveCalculator
from eligibility import EligibilityValidator
from itertools import combinations, permutations


class DroneSortieExtractor:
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

        self.objective = ObjectiveCalculator(
            instance,
            config,
            matrix
        )

        self.eligibility = EligibilityValidator(
            instance
        )

        self.max_customers = config.get(
            "constraints",
            "max_customers_per_sortie"
        )

        self.drone_map = {
            drone.drone_id: drone
            for drone in instance.drones
        }

        self.evaluation_count = 0
        self.time_budget = None

    # 1. Find vehicle pair

    def get_pair(self, solution, pair_id):

        for pair in solution.vehicle_pairs:

            check_active_budget()
            if pair.pair_id == pair_id:
                return pair

        raise KeyError(
            f"Vehicle pair {pair_id} not found"
        )

    # 2. Find next available sortie index

    def next_sortie_index(self, pair):

        return max(
            (
                sortie.sortie_index
                for sortie in pair.sorties
            ),
            default=-1
        ) + 1

    # 3. Identify protected truck nodes

    def get_protected_nodes(self, pair):

        protected = {
            self.instance.depot.depot_id
        }

        for sortie in pair.sorties:
            check_active_budget()
            protected.add(sortie.launch_node)

            protected.add(sortie.recovery_node)

        return protected

    # 4. Check individual drone eligibility

    def is_eligible(self, customer_id, pair_id):

        customer = self.instance.get_customer(
            customer_id
        )

        drone = self.drone_map[pair_id]

        result = self.eligibility.check_customer(
            customer,
            drone
        )

        return result["eligible"]

    # 5. Create a sortie extraction candidate

    def create_candidate(
            self,
            solution,
            pair_id,
            start_index,
            customer_count
    ):

        if not 1 <= customer_count <= self.max_customers:
            return None

        pair = self.get_pair(solution, pair_id)

        route = pair.truck_route

        end_index = start_index + customer_count

        if start_index < 1:
            return None

        if end_index >= len(route):
            return None

        launch_node = route[start_index - 1]

        recovery_node = route[end_index]

        customers = route[start_index:end_index]

        if launch_node == recovery_node:
            return None

        protected = self.get_protected_nodes(
            pair
        )

        if any(
                customer_id in protected
                for customer_id in customers
        ):
            return None

        if not all(
                self.is_eligible(customer_id, pair_id)
                for customer_id in customers
        ):
            return None

        candidate = deepcopy(solution)
        pair = self.get_pair(candidate, pair_id)
        route = pair.truck_route

        # Remove customers from truck route

        del route[start_index:end_index]

        # Create new drone sortie

        sortie = Sortie(
            sortie_index=self.next_sortie_index(pair),
            launch_node=launch_node,
            recovery_node=recovery_node,
            customers=list(customers)
        )

        pair.sorties.append(sortie)

        return candidate

    # 6. Evaluate candidate

    def evaluate(self, solution):

        check_active_budget()
        self.check_budget()
        self.evaluation_count += 1

        return self.objective.evaluate(
            solution,
            allow_unserved=True
        )

    # 7. Find best improving sortie

    def create_advanced_candidate(
            self,
            solution,
            pair_id,
            launch_index,
            recovery_index,
            customers
    ):

        check_active_budget()
        pair = self.get_pair(solution, pair_id)

        route = pair.truck_route

        if not (
                0 <= launch_index
                < recovery_index
                < len(route)
        ):
            return None

        customers = list(customers)

        if not 1 <= len(customers) <= self.max_customers:
            return None

        if len(set(customers)) != len(customers):
            return None

        launch_node = route[launch_index]

        recovery_node = route[recovery_index]

        if launch_node == recovery_node:
            return None

        intermediate = route[
            launch_index + 1:recovery_index
        ]

        protected = self.get_protected_nodes(pair)

        for customer_id in customers:

            check_active_budget()
            if customer_id not in intermediate:
                return None

            if customer_id in protected:
                return None

            if not self.is_eligible(
                    customer_id, pair_id
            ):
                return None

        candidate = deepcopy(solution)
        pair = self.get_pair(candidate, pair_id)
        pair.truck_route = [
            node for node in route
            if node not in customers
        ]

        pair.sorties.append(
            Sortie(
                sortie_index=self.next_sortie_index(pair),
                launch_node=launch_node,
                recovery_node=recovery_node,
                customers=customers
            )
        )

        return candidate

    def generate_advanced_candidates(
            self,
            solution,
            max_segment_span=None
    ):

        for pair in solution.vehicle_pairs:

            check_active_budget()
            self.check_budget()
            route = pair.truck_route

            protected = self.get_protected_nodes(pair)

            drone = self.drone_map[pair.pair_id]

            eligible_nodes = {c for c in route if c not in protected and self.is_eligible(c, pair.pair_id)}
            customer_map = {c: self.instance.get_customer(c) for c in eligible_nodes}

            for launch_index in range(len(route) - 2):

                check_active_budget()
                self.check_budget()
                stop = len(route)

                if max_segment_span is not None:
                    stop = min(
                        stop,
                        launch_index + max_segment_span + 1
                    )

                for recovery_index in range(
                        launch_index + 2,
                        stop
                ):

                    check_active_budget()
                    self.check_budget()
                    launch = route[launch_index]

                    recovery = route[recovery_index]

                    if launch == recovery:
                        continue

                    eligible = [

                        customer_id

                        for customer_id in route[
                            launch_index + 1:recovery_index
                        ]

                        if customer_id in eligible_nodes
                    ]

                    max_size = min(
                        self.max_customers,
                        len(eligible)
                    )

                    for size in range(1, max_size + 1):

                        check_active_budget()
                        self.check_budget()
                        for subset in combinations(
                                eligible, size
                        ):

                            check_active_budget()
                            self.check_budget()
                            delivery_load = sum(

                                customer_map[c].weight

                                for c in subset

                                if customer_map[c].is_delivery()
                            )

                            pickup_load = sum(

                                customer_map[c].weight

                                for c in subset

                                if customer_map[c].is_pickup()
                            )

                            if max(
                                    delivery_load,
                                    pickup_load
                            ) > drone.capacity + self.EPSILON:
                                continue

                            for order in permutations(subset):

                                check_active_budget()
                                self.check_budget()
                                drone_route = [
                                    launch,
                                    *order,
                                    recovery
                                ]

                                distance = (
                                    self.matrix.drone_route_distance(
                                        drone_route
                                    )
                                )

                                if (
                                        distance
                                        > drone.max_range_km
                                        + self.EPSILON
                                ):
                                    continue

                                candidate = (
                                    self.create_advanced_candidate(
                                        solution,
                                        pair.pair_id,
                                        launch_index,
                                        recovery_index,
                                        order
                                    )
                                )

                                if candidate is not None:
                                    yield candidate, pair.pair_id

    def find_best_extraction(
            self,
            solution,
            current_cost=None
    ):

        if current_cost is None:

            current_result = self.evaluate(solution)

            if not current_result["feasible"]:
                return None

            current_cost = current_result["z_total"]

        best = None

        best_saving = self.EPSILON

        # Exhaustive search for small instances.
        # Restricted segment search for larger instances.

        max_span = (
            None
            if self.instance.customer_count <= 20
            else 8
        )

        for candidate, pair_id in (
                self.generate_advanced_candidates(
                    solution,
                    max_segment_span=max_span
                )
        ):

            check_active_budget()
            result = self.evaluate(candidate)

            if not result["feasible"]:
                continue

            saving = current_cost - result["z_total"]

            if saving > best_saving:
                candidate_pair = self.get_pair(
                    candidate,
                    pair_id
                )

                new_sortie = candidate_pair.sorties[-1]

                best_saving = saving

                best = {
                    "solution": candidate,
                    "pair_id": pair_id,
                    "sortie_index": new_sortie.sortie_index,
                    "launch_node": new_sortie.launch_node,
                    "recovery_node": new_sortie.recovery_node,
                    "customers": list(new_sortie.customers),
                    "old_cost": current_cost,
                    "new_cost": result["z_total"],
                    "saving": saving,
                    "evaluation": result
                }

        return best

    # 8. Main extraction algorithm

    def check_budget(self):
        if self.time_budget is not None:
            self.time_budget.check()

    def extract(self, solution: Solution, max_iterations=None, time_budget=None):
        previous_budget = self.time_budget
        self.time_budget = time_budget
        try:
            return self._extract_impl(solution, max_iterations)
        finally:
            self.time_budget = previous_budget

    def _extract_impl(self, solution: Solution, max_iterations=None):
        self.check_budget()
        self.evaluation_count = 0

        current_solution = deepcopy(solution)

        initial_result = self.evaluate(
            current_solution
        )

        if not initial_result["feasible"]:
            raise ValueError(
                "Initial solution is infeasible"
            )

        current_result = initial_result

        extraction_history = []

        if max_iterations is None:
            max_iterations = (
                self.instance.customer_count
            )

        if max_iterations < 0:
            raise ValueError(
                "Negative iteration limit"
            )

        for iteration in range(max_iterations):

            check_active_budget()
            self.check_budget()
            best = self.find_best_extraction(
                current_solution,
                current_result["z_total"]
            )

            if best is None:
                break

            current_solution = best["solution"]

            current_result = best["evaluation"]

            extraction_history.append({

                key: value

                for key, value in best.items()

                if key not in (
                    "solution",
                    "evaluation"
                )
            })

        truck_customer_count = sum(

            len(pair.get_truck_customers())

            for pair in current_solution.vehicle_pairs
        )

        drone_customer_count = sum(

            len(pair.get_drone_customers())

            for pair in current_solution.vehicle_pairs
        )

        sortie_count = sum(

            len(pair.sorties)

            for pair in current_solution.vehicle_pairs
        )

        return {
            "solution": current_solution,
            "feasible": current_result["feasible"],
            "complete": current_result["complete"],
            "initial_cost": initial_result["z_total"],
            "final_cost": current_result["z_total"],
            "total_saving": (
                    initial_result["z_total"]
                    - current_result["z_total"]
            ),
            "truck_customer_count": truck_customer_count,
            "drone_customer_count": drone_customer_count,
            "sortie_count": sortie_count,
            "extraction_history": extraction_history,
            "evaluation_count": self.evaluation_count,
            "objective": current_result
        }

    # 9. Print extraction report

    def print_report(self, result):

        print("\n" + "=" * 55)

        print("DRONE SORTIE EXTRACTION REPORT")

        print("=" * 55)

        print("Feasible:", result["feasible"])

        print("Complete:", result["complete"])

        print(
            f"Initial cost: {result['initial_cost']:.6f}"
        )

        print(
            f"Final cost:   {result['final_cost']:.6f}"
        )

        print(
            f"Total saving: {result['total_saving']:.6f}"
        )

        print(
            "Truck customers:",
            result["truck_customer_count"]
        )

        print(
            "Drone customers:",
            result["drone_customer_count"]
        )

        print(
            "Sortie count:",
            result["sortie_count"]
        )

        print(
            "Candidate evaluations:",
            result["evaluation_count"]
        )

        for pair in result["solution"].vehicle_pairs:

            print("\nPair:", pair.pair_id)

            print(
                "Truck route:",
                " -> ".join(
                    map(str, pair.truck_route)
                )
            )

            for sortie in pair.sorties:
                print(
                    "Drone sortie",
                    sortie.sortie_index,
                    ":",
                    " -> ".join(
                        map(str, sortie.get_route())
                    )
                )

        print("\nExtraction history:")

        for event in result["extraction_history"]:
            print(
                "Customers:", event["customers"],
                "| Saving:", round(event["saving"], 6)
            )

        print("=" * 55)


# ==================================================
# TESTS
# ==================================================

if __name__ == "__main__":

    from pathlib import Path

    from data_loader import load_instance
    from clustering import CustomerClustering
    from route_constructor import TruckRouteConstructor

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

    clustering = CustomerClustering(
        instance,
        config,
        seed=0
    )

    clusters = clustering.run()

    constructor = TruckRouteConstructor(
        instance,
        config,
        matrix
    )

    construction = constructor.construct(
        clusters["clusters"]
    )

    initial_solution = construction["solution"]

    extractor = DroneSortieExtractor(
        instance,
        config,
        matrix
    )

    original = deepcopy(initial_solution)

    pair = initial_solution.vehicle_pairs[0]

    # TEST 1: Initial truck-only solution

    print("\n--- Initial Solution Test ---")

    initial = extractor.evaluate(
        initial_solution
    )

    assert initial["feasible"] is True

    assert initial["complete"] is True

    assert len(pair.sorties) == 0

    print("Initial solution passed!")

    # TEST 2: Drone eligibility

    print("\n--- Eligibility Test ---")

    assert extractor.is_eligible(1, 1)

    assert not extractor.is_eligible(15, 1)

    print("Drone eligibility passed!")

    # TEST 3: Candidate extraction

    print("\n--- Candidate Extraction Test ---")

    index = pair.truck_route.index(1)

    candidate = extractor.create_candidate(
        initial_solution,
        1,
        index,
        1
    )

    assert candidate is not None

    candidate_pair = candidate.vehicle_pairs[0]

    assert 1 not in candidate_pair.truck_route

    assert len(candidate_pair.sorties) == 1

    assert candidate_pair.sorties[0].customers == [1]

    assert 1 in pair.truck_route

    print("Candidate extraction passed!")

    # TEST 4: Reject overweight customer

    print("\n--- Overweight Customer Test ---")

    index = pair.truck_route.index(15)

    invalid = extractor.create_candidate(
        initial_solution,
        1,
        index,
        1
    )

    assert invalid is None

    print("Overweight customer correctly rejected!")

    # TEST 5: Invalid extraction positions

    print("\n--- Invalid Position Test ---")

    assert extractor.create_candidate(
        initial_solution,
        1,
        0,
        1
    ) is None

    assert extractor.create_candidate(
        initial_solution,
        1,
        1,
        0
    ) is None

    assert extractor.create_candidate(
        initial_solution,
        1,
        1,
        extractor.max_customers + 1
    ) is None

    print("Invalid positions correctly rejected!")

    # TEST 6: Multi-customer candidate

    print("\n--- Multi-Customer Sortie Test ---")

    multi_candidate = None

    for index in range(
            1,
            len(pair.truck_route) - 2
    ):

        multi_candidate = extractor.create_candidate(
            initial_solution,
            1,
            index,
            2
        )

        if multi_candidate is not None:
            break

    assert multi_candidate is not None

    assert len(
        multi_candidate.vehicle_pairs[0]
        .sorties[0].customers
    ) == 2

    print("Multi-customer candidate created!")

    # TEST 7: Best improving extraction

    print("\n--- Best Extraction Test ---")

    best = extractor.find_best_extraction(
        initial_solution
    )

    if best is not None:

        assert best["saving"] > 0

        assert best["evaluation"]["feasible"]

        print(
            "Best customers:",
            best["customers"]
        )

        print("Saving:", best["saving"])

    else:

        print("No improving extraction found.")

    print("Best extraction test passed!")

    # TEST 8: Complete extraction

    print("\n--- Full Extraction Test ---")

    result = extractor.extract(
        initial_solution
    )

    extractor.print_report(result)

    assert result["feasible"] is True

    assert result["complete"] is True

    assert (
            result["final_cost"]
            <= result["initial_cost"] + 1e-9
    )

    assert (
            result["truck_customer_count"]
            + result["drone_customer_count"]
            == 15
    )

    print("Full extraction passed!")

    # TEST 9: Final feasibility

    print("\n--- Final Feasibility Test ---")

    validation = (
        extractor.objective.validator
        .validate_solution(
            result["solution"],
            allow_unserved=False,
            fail_fast=False
        )
    )

    assert validation["feasible"] is True

    assert validation["violation_count"] == 0

    print("Final feasibility passed!")

    # TEST 10: Positive saving history

    print("\n--- Saving History Test ---")

    for event in result["extraction_history"]:
        assert event["saving"] > 0

        assert event["new_cost"] < event["old_cost"]

    total = sum(
        event["saving"]
        for event in result["extraction_history"]
    )

    assert abs(
        total - result["total_saving"]
    ) < 1e-6

    print("Saving history passed!")

    # TEST 11: Original solution unchanged

    print("\n--- Original Solution Test ---")

    assert initial_solution == original

    assert len(
        initial_solution.vehicle_pairs[0].sorties
    ) == 0

    print("Original solution unchanged!")

    # TEST 12: Zero iteration limit

    print("\n--- Iteration Limit Test ---")

    zero = extractor.extract(
        initial_solution,
        max_iterations=0
    )

    assert zero["solution"] == original

    assert abs(zero["total_saving"]) < 1e-9

    print("Iteration limit passed!")

    # TEST 13: Reproducibility

    print("\n--- Reproducibility Test ---")

    repeated = extractor.extract(
        initial_solution
    )

    assert repeated["solution"] == result["solution"]

    assert abs(
        repeated["final_cost"]
        - result["final_cost"]
    ) < 1e-9

    print("Reproducibility passed!")

    print("\nALL DRONE SORTIE EXTRACTION TESTS PASSED!")

    # TEST 14: Non-consecutive customers

    print("\n--- Non-Consecutive Customers Test ---")

    route = pair.truck_route

    eligible_positions = [

        i for i in range(1, len(route) - 1)

        if extractor.is_eligible(route[i], 1)
    ]

    first, second = next(

        (i, j)

        for i in eligible_positions

        for j in eligible_positions

        if j > i + 1

        and route[i - 1] != route[j + 1]
    )

    selected = [
        route[first],
        route[second]
    ]

    advanced = extractor.create_advanced_candidate(
        initial_solution,
        1,
        first - 1,
        second + 1,
        selected
    )

    assert advanced is not None

    assert (
            advanced.vehicle_pairs[0].sorties[-1].customers
            == selected
    )

    assert route[first + 1] in (
        advanced.vehicle_pairs[0].truck_route
    )

    print("Non-consecutive extraction passed!")

    # TEST 15: Permutation support

    print("\n--- Permutation Test ---")

    reversed_candidate = (
        extractor.create_advanced_candidate(
            initial_solution,
            1,
            first - 1,
            second + 1,
            selected[::-1]
        )
    )

    assert reversed_candidate is not None

    assert (
            reversed_candidate.vehicle_pairs[0]
            .sorties[-1].customers
            == selected[::-1]
    )

    print("Permutation test passed!")

    # TEST 16: Advanced solution feasibility

    print("\n--- Advanced Feasibility Test ---")

    advanced_result = extractor.extract(
        initial_solution
    )

    assert advanced_result["feasible"]

    assert advanced_result["complete"]

    assert (
            advanced_result["final_cost"]
            <= advanced_result["initial_cost"] + 1e-9
    )

    assert initial_solution == original

    extractor.print_report(advanced_result)

    print("Advanced feasibility passed!")

    print("\nALL ADVANCED EXTRACTION TESTS PASSED!")
