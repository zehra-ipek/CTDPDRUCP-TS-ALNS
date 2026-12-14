from collections import Counter
from models import Instance, Solution


class StructuralValidator:

    def __init__(self, instance: Instance):

        self.instance = instance
    def check_customer_assignment(
        self,
        solution: Solution,
        allow_unserved=False
    ):

        violations = []


        expected_customers = {
            customer.customer_id
            for customer in self.instance.customers
        }

        assigned_customers = []

        depot_id = self.instance.depot.depot_id

        for pair in solution.vehicle_pairs:

            assigned_customers.extend(
                node
                for node in pair.truck_route
                if node != depot_id
            )

            assigned_customers.extend(
                pair.get_drone_customers()
            )

        customer_counts = Counter(
            assigned_customers
        )

        assigned_set = set(assigned_customers)

        unserved_set = set(
            solution.unserved_customers
        )

        duplicate_customers = sorted(
            customer_id
            for customer_id, count
            in customer_counts.items()
            if count > 1
        )

        missing_customers = sorted(
            expected_customers - assigned_set
        )

        unknown_customers = sorted(
            (assigned_set | unserved_set)
            - expected_customers
        )

        if duplicate_customers:

            violations.append({
                "reason": "Duplicate customer assignment",
                "customers": duplicate_customers
            })

        if unknown_customers:

            violations.append({
                "reason": "Unknown customer ID",
                "customers": unknown_customers
            })

        if missing_customers and not allow_unserved:

            violations.append({
                "reason": "Missing customers",
                "customers": missing_customers
            })

        if unserved_set != set(missing_customers):

            violations.append({
                "reason": "Inconsistent unserved customers"
            })

        if len(solution.unserved_customers) != len(unserved_set):

            violations.append({
                "reason": "Duplicate unserved customers"
            })

        return {
            "feasible": len(violations) == 0,
            "expected_count": len(expected_customers),
            "assigned_count": len(assigned_customers),
            "unique_count": len(assigned_set),
            "duplicate_customers": duplicate_customers,
            "missing_customers": missing_customers,
            "unknown_customers": unknown_customers,
            "violations": violations
        }
    def check_truck_route(self, pair):

        violations = []

        route = pair.truck_route

        depot_id = self.instance.depot.depot_id

        valid_nodes = {
            customer.customer_id
            for customer in self.instance.customers
        }

        valid_nodes.add(depot_id)

        # 1. Minimum route length

        if len(route) < 2:

            violations.append({
                "reason": "Invalid route length"
            })

        else:

            # 2. Start and end depot

            if route[0] != depot_id:

                violations.append({
                    "reason": "Route must start at depot"
                })

            if route[-1] != depot_id:

                violations.append({
                    "reason": "Route must end at depot"
                })

            # 3. Intermediate depot

            if depot_id in route[1:-1]:

                violations.append({
                    "reason": "Intermediate depot visit"
                })

        # 4. Unknown nodes

        unknown_nodes = sorted(
            set(route) - valid_nodes
        )

        if unknown_nodes:

            violations.append({
                "reason": "Unknown route nodes",
                "nodes": unknown_nodes
            })

        # 5. Duplicate visits

        counts = Counter(
            node for node in route
            if node != depot_id
        )

        duplicates = sorted(
            node
            for node, count in counts.items()
            if count > 1
        )

        if duplicates:

            violations.append({
                "reason": "Duplicate truck visits",
                "nodes": duplicates
            })

        return {
            "feasible": len(violations) == 0,
            "pair_id": pair.pair_id,
            "violations": violations
        }
    def check_sortie(self, pair, sortie,
                     max_customers_per_sortie):

        violations = []
        if sortie.launch_node == 0:
            violations.append({
                "reason": "Depot launch is not allowed"
            })

        if sortie.recovery_node == 0:
            violations.append({
                "reason": "Depot recovery is not allowed"
            })

        route = pair.truck_route

        depot_id = self.instance.depot.depot_id

        launch = sortie.launch_node
        recovery = sortie.recovery_node

        customers = sortie.customers

        valid_customers = {
            customer.customer_id
            for customer in self.instance.customers
        }

        # 1. Launch node validation

        if launch not in route:

            violations.append({
                "reason": "Launch node not in truck route",
                "node": launch
            })

        # 2. Recovery node validation

        if recovery not in route:

            violations.append({
                "reason": "Recovery node not in truck route",
                "node": recovery
            })

        # 3. Different launch and recovery nodes

        if launch == recovery:

            violations.append({
                "reason": "Same launch and recovery node"
            })

        # 4. Launch and recovery sequence

        launch_index = None
        recovery_index = None

        if launch in route and recovery in route:

            launch_index = route.index(launch)

            if recovery == depot_id:

                recovery_index = len(route) - 1

            else:

                recovery_index = route.index(recovery)

            if launch_index >= recovery_index:

                violations.append({
                    "reason": "Invalid launch-recovery sequence"
                })

        # 5. Minimum customer count

        if len(customers) == 0:

            violations.append({
                "reason": "Empty sortie"
            })

        # 6. Maximum customer count

        if len(customers) > max_customers_per_sortie:

            violations.append({
                "reason": "Maximum sortie size exceeded",
                "count": len(customers),
                "limit": max_customers_per_sortie
            })

        # 7. Unknown customers

        unknown_customers = sorted(
            set(customers) - valid_customers
        )

        if unknown_customers:

            violations.append({
                "reason": "Unknown sortie customers",
                "customers": unknown_customers
            })

        # 8. Duplicate customers

        counts = Counter(customers)

        duplicates = sorted(
            node
            for node, count in counts.items()
            if count > 1
        )

        if duplicates:

            violations.append({
                "reason": "Duplicate sortie customers",
                "customers": duplicates
            })

        # 9. Truck-drone assignment conflict

        conflicts = sorted(
            set(customers) & set(route)
        )

        if conflicts:

            violations.append({
                "reason": "Truck-drone customer conflict",
                "customers": conflicts
            })

        return {
            "feasible": len(violations) == 0,
            "sortie_index": sortie.sortie_index,
            "launch_index": launch_index,
            "recovery_index": recovery_index,
            "customer_count": len(customers),
            "violations": violations
        }
    def check_sortie_overlap(
        self,
        pair,
        max_customers_per_sortie
    ):

        violations = []

        intervals = []

        # 1. Validate individual sorties

        for sortie in pair.sorties:

            result = self.check_sortie(
                pair,
                sortie,
                max_customers_per_sortie
            )

            if not result["feasible"]:

                violations.append({
                    "reason": "Invalid individual sortie",
                    "sortie_index": sortie.sortie_index,
                    "details": result["violations"]
                })

                continue

            intervals.append({
                "sortie_index": sortie.sortie_index,
                "launch_index": result["launch_index"],
                "recovery_index": result["recovery_index"]
            })

        # 2. Sort by launch index

        intervals.sort(
            key=lambda item: item["launch_index"]
        )

        # 3. Check overlapping intervals

        latest_interval = None

        for current in intervals:

            if latest_interval is not None:

                if (
                    current["launch_index"]
                    < latest_interval["recovery_index"]
                ):

                    violations.append({
                        "reason": "Overlapping sorties",
                        "first_sortie":
                            latest_interval["sortie_index"],
                        "second_sortie":
                            current["sortie_index"]
                    })

            if (
                latest_interval is None
                or current["recovery_index"]
                > latest_interval["recovery_index"]
            ):

                latest_interval = current

        return {
            "feasible": len(violations) == 0,
            "pair_id": pair.pair_id,
            "sortie_count": len(pair.sorties),
            "intervals": intervals,
            "violations": violations
        }
    def check_vehicle_pairs(self, solution: Solution):

        violations = []

        pairs = solution.vehicle_pairs

        available_count = self.instance.vehicle_pair_count

        depot_id = self.instance.depot.depot_id

        # 1. Available fleet size

        if len(pairs) > available_count:

            violations.append({
                "reason": "Vehicle pair count exceeded",
                "count": len(pairs),
                "limit": available_count
            })

        # 2. Valid vehicle pair IDs

        valid_pair_ids = set(
            range(1, available_count + 1)
        )

        pair_ids = [
            pair.pair_id
            for pair in pairs
        ]

        unknown_pairs = sorted(
            set(pair_ids) - valid_pair_ids
        )

        if unknown_pairs:

            violations.append({
                "reason": "Unknown vehicle pair",
                "pair_ids": unknown_pairs
            })

        # 3. Duplicate vehicle pairs

        counts = Counter(pair_ids)

        duplicate_pairs = sorted(
            pair_id
            for pair_id, count in counts.items()
            if count > 1
        )

        if duplicate_pairs:

            violations.append({
                "reason": "Duplicate vehicle pair",
                "pair_ids": duplicate_pairs
            })

        # 4. Validate each pair

        for pair in pairs:

            sortie_indices = [
                sortie.sortie_index
                for sortie in pair.sorties
            ]

            sortie_counts = Counter(
                sortie_indices
            )

            duplicate_sorties = sorted(
                index
                for index, count in sortie_counts.items()
                if count > 1
            )

            if duplicate_sorties:

                violations.append({
                    "reason": "Duplicate sortie index",
                    "pair_id": pair.pair_id,
                    "sortie_indices": duplicate_sorties
                })

            # 5. Unused vehicle cannot have sorties

            if pair.truck_route == [depot_id, depot_id]:

                if pair.sorties:

                    violations.append({
                        "reason": "Unused vehicle has sorties",
                        "pair_id": pair.pair_id
                    })

        return {
            "feasible": len(violations) == 0,
            "available_pairs": available_count,
            "solution_pair_count": len(pairs),
            "duplicate_pairs": duplicate_pairs,
            "unknown_pairs": unknown_pairs,
            "violations": violations
        }
    def validate_solution(
        self,
        solution: Solution,
        max_customers_per_sortie,
        allow_unserved=False
    ):

        violations = []

        # 1. Vehicle pair validation

        vehicle_result = self.check_vehicle_pairs(
            solution
        )

        violations.extend(
            vehicle_result["violations"]
        )

        # 2. Customer assignment validation

        assignment_result = self.check_customer_assignment(
            solution,
            allow_unserved=allow_unserved
        )

        violations.extend(
            assignment_result["violations"]
        )

        # 3. Individual vehicle pair validation

        pair_results = []

        for pair in solution.vehicle_pairs:

            truck_result = self.check_truck_route(
                pair
            )

            for violation in truck_result["violations"]:

                violations.append({
                    **violation,
                    "pair_id": pair.pair_id
                })

            overlap_result = None

            # Check sorties only if truck route is valid

            if truck_result["feasible"]:

                overlap_result = self.check_sortie_overlap(
                    pair,
                    max_customers_per_sortie
                )

                for violation in overlap_result["violations"]:

                    violations.append({
                        **violation,
                        "pair_id": pair.pair_id
                    })

            pair_results.append({
                "pair_id": pair.pair_id,
                "truck_result": truck_result,
                "overlap_result": overlap_result
            })

        return {
            "feasible": len(violations) == 0,
            "vehicle_result": vehicle_result,
            "assignment_result": assignment_result,
            "pair_results": pair_results,
            "violation_count": len(violations),
            "violations": violations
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

    validator = StructuralValidator(instance)

    print("--- Customer Assignment Test ---")

    result = validator.check_customer_assignment(
        solution
    )

    for key, value in result.items():

        print(key, ":", value)

    assert result["feasible"] is True

    print("\nCustomer assignment test passed!")
    from copy import deepcopy

    print("\n--- Customer Assignment Negative Tests ---")

    # Test 1: Duplicate customer

    test_solution = deepcopy(solution)

    test_solution.vehicle_pairs[0].truck_route.insert(
        1, 14
    )

    result = validator.check_customer_assignment(
        test_solution
    )

    print("\nDuplicate Customer Test")
    print("Feasible:", result["feasible"])
    print("Violations:", result["violations"])

    assert result["feasible"] is False
    assert 14 in result["duplicate_customers"]

    # Test 2: Missing customer

    test_solution = deepcopy(solution)

    test_solution.vehicle_pairs[0].truck_route.remove(7)

    result = validator.check_customer_assignment(
        test_solution
    )

    print("\nMissing Customer Test")
    print("Feasible:", result["feasible"])
    print("Violations:", result["violations"])

    assert result["feasible"] is False
    assert 7 in result["missing_customers"]

    # Test 3: Unknown customer

    test_solution = deepcopy(solution)

    test_solution.vehicle_pairs[0].truck_route.insert(
        1, 999
    )

    result = validator.check_customer_assignment(
        test_solution
    )

    print("\nUnknown Customer Test")
    print("Feasible:", result["feasible"])
    print("Violations:", result["violations"])

    assert result["feasible"] is False
    assert 999 in result["unknown_customers"]

    # Test 4: Valid partial solution

    test_solution = deepcopy(solution)

    test_solution.vehicle_pairs[0].truck_route.remove(7)

    test_solution.unserved_customers.append(7)

    result = validator.check_customer_assignment(
        test_solution,
        allow_unserved=True
    )

    print("\nPartial Solution Test")
    print("Feasible:", result["feasible"])
    print("Violations:", result["violations"])

    assert result["feasible"] is True

    # Test 5: Inconsistent unserved list

    test_solution = deepcopy(solution)

    test_solution.unserved_customers.append(7)

    result = validator.check_customer_assignment(
        test_solution,
        allow_unserved=True
    )

    print("\nInconsistent Unserved Test")
    print("Feasible:", result["feasible"])
    print("Violations:", result["violations"])

    assert result["feasible"] is False

    # Test 6: Original solution protection

    result = validator.check_customer_assignment(
        solution
    )

    assert result["feasible"] is True

    print("\nAll customer assignment tests passed!")
    from dataclasses import replace

    print("\n--- Truck Route Tests ---")

    original_pair = solution.vehicle_pairs[0]

    test_cases = [
        ("Valid route", [0, 1, 2, 3, 0], True),

        ("Invalid start", [1, 2, 3, 0], False),

        ("Invalid end", [0, 1, 2, 3], False),

        ("Duplicate visit", [0, 1, 2, 1, 0], False),

        ("Unknown node", [0, 1, 999, 0], False),

        ("Intermediate depot", [0, 1, 0, 2, 0], False),

        ("Unused vehicle", [0, 0], True),

        ("Empty route", [], False)
    ]

    for name, route, expected in test_cases:

        test_pair = replace(
            original_pair,
            truck_route=route,
            sorties=[]
        )

        result = validator.check_truck_route(
            test_pair
        )

        print("\nTest:", name)
        print("Route:", route)
        print("Feasible:", result["feasible"])
        print("Violations:", result["violations"])

        assert result["feasible"] == expected

    print("\nAll truck route tests passed!")
    from config import Config

    config = Config(
        experiment / "config_used.json"
    )

    max_customers = config.get(
        "constraints",
        "max_customers_per_sortie"
    )

    print("\n--- Drone Sortie Tests ---")

    print("Maximum customers per sortie:",
          max_customers)

    for pair in solution.vehicle_pairs:

        for sortie in pair.sorties:

            result = validator.check_sortie(
                pair,
                sortie,
                max_customers
            )

            print("\nSortie:", sortie.sortie_index)

            print("Launch:", sortie.launch_node)

            print("Recovery:", sortie.recovery_node)

            for key, value in result.items():

                print(key, ":", value)

            assert result["feasible"] is True

    print("\nAll reference sortie tests passed!")
    print("\n--- Drone Sortie Negative Tests ---")

    original_pair = solution.vehicle_pairs[0]

    original_sortie = original_pair.sorties[0]

    test_cases = [
        ("Normal sortie", 11, [14], 2, True),

        ("Invalid launch", 999, [14], 2, False),

        ("Invalid recovery", 11, [14], 999, False),

        ("Same node", 11, [14], 11, False),

        ("Reverse sequence", 2, [14], 11, False),

        ("Empty sortie", 11, [], 2, False),

        ("Maximum size", 11, [14, 5, 3, 12], 2, False),

        ("Duplicate customer", 11, [14, 14], 2, False),

        ("Unknown customer", 11, [999], 2, False),

        ("Truck conflict", 11, [7], 2, False),

        ("Depot launch", 0, [14], 2, False),

        ("Depot recovery", 11, [14], 0, False),

        ("Depot to depot", 0, [14], 0, False)
    ]

    for name, launch, customers, recovery, expected in test_cases:

        test_sortie = replace(
            original_sortie,
            launch_node=launch,
            customers=customers,
            recovery_node=recovery
        )

        result = validator.check_sortie(
            original_pair,
            test_sortie,
            max_customers
        )

        print("\nTest:", name)

        print("Route:", test_sortie.get_route())

        print("Feasible:", result["feasible"])

        print("Violations:", result["violations"])

        assert result["feasible"] == expected

    print("\nAll drone sortie tests passed!")
    print("\n--- Sortie Overlap Test ---")

    for pair in solution.vehicle_pairs:

        result = validator.check_sortie_overlap(
            pair,
            max_customers
        )

        for key, value in result.items():

            print(key, ":", value)

        assert result["feasible"] is True

    print("\nReference overlap test passed!")
    print("\n--- Sortie Overlap Negative Tests ---")

    original_pair = solution.vehicle_pairs[0]

    s0, s1, s2 = original_pair.sorties

    test_cases = [

        (
            "Normal sorties",
            [s0, s1, s2],
            True
        ),

        (
            "Overlapping sorties",
            [
                replace(s0, recovery_node=8),
                s1,
                s2
            ],
            False
        ),

        (
            "Recovery and relaunch",
            [
                replace(s0, recovery_node=4),
                s1,
                s2
            ],
            True
        ),

        (
            "Same launch node",
            [
                s0,
                replace(s1, launch_node=11),
                s2
            ],
            False
        ),

        (
            "Nested sorties",
            [
                replace(s0, recovery_node=15),
                s1,
                s2
            ],
            False
        ),

        (
            "Unsorted sorties",
            [s2, s0, s1],
            True
        ),

        (
            "No sorties",
            [],
            True
        ),

        (
            "Single sortie",
            [s0],
            True
        ),

        (
            "Invalid individual sortie",
            [
                replace(s0, launch_node=999),
                s1,
                s2
            ],
            False
        )
    ]

    for name, sorties, expected in test_cases:

        test_pair = replace(
            original_pair,
            sorties=sorties
        )

        result = validator.check_sortie_overlap(
            test_pair,
            max_customers
        )

        print("\nTest:", name)

        print("Feasible:", result["feasible"])

        print("Intervals:", result["intervals"])

        print("Violations:", result["violations"])

        assert result["feasible"] == expected

    print("\nAll sortie overlap tests passed!")
    print("\n--- Vehicle Pair Validation ---")

    result = validator.check_vehicle_pairs(
        solution
    )

    for key, value in result.items():

        print(key, ":", value)

    assert result["feasible"] is True

    print("\nReference vehicle pair test passed!")
    print("\n--- Vehicle Pair Negative Tests ---")

    original_pair = solution.vehicle_pairs[0]

    s0, s1, s2 = original_pair.sorties

    test_cases = [

        (
            "Normal pair",
            [original_pair],
            True
        ),

        (
            "Duplicate pair",
            [original_pair, original_pair],
            False
        ),

        (
            "Unknown pair",
            [replace(original_pair, pair_id=999)],
            False
        ),

        (
            "Duplicate sortie index",
            [
                replace(
                    original_pair,
                    sorties=[
                        s0,
                        replace(s1, sortie_index=0),
                        s2
                    ]
                )
            ],
            False
        ),

        (
            "Unused vehicle",
            [
                replace(
                    original_pair,
                    truck_route=[0, 0],
                    sorties=[]
                )
            ],
            True
        ),

        (
            "Unused vehicle with sorties",
            [
                replace(
                    original_pair,
                    truck_route=[0, 0]
                )
            ],
            False
        ),

        (
            "Empty fleet",
            [],
            True
        )
    ]

    for name, pairs, expected in test_cases:

        test_solution = replace(
            solution,
            vehicle_pairs=pairs
        )

        result = validator.check_vehicle_pairs(
            test_solution
        )

        print("\nTest:", name)

        print("Feasible:", result["feasible"])

        print("Violations:", result["violations"])

        assert result["feasible"] == expected

    print("\nAll vehicle pair tests passed!")

    print("\n--- Integrated Structural Validation ---")

    result = validator.validate_solution(
        solution,
        max_customers
    )

    print("Feasible:", result["feasible"])

    print("Vehicle feasible:",
          result["vehicle_result"]["feasible"])

    print("Assignment feasible:",
          result["assignment_result"]["feasible"])

    print("Violation count:",
          result["violation_count"])

    print("Violations:",
          result["violations"])

    for pair_result in result["pair_results"]:

        print("\nPair:", pair_result["pair_id"])

        print(
            "Truck feasible:",
            pair_result["truck_result"]["feasible"]
        )

        print(
            "Sorties feasible:",
            pair_result["overlap_result"]["feasible"]
        )

    assert result["feasible"] is True

    print("\nIntegrated structural test passed!")
    print("\n--- Integrated Negative Tests ---")

    # Test 1: Duplicate customer

    test_solution = deepcopy(solution)

    test_solution.vehicle_pairs[0].truck_route.insert(
        1, 14
    )

    result = validator.validate_solution(
        test_solution,
        max_customers
    )

    print("\nDuplicate Customer Test")
    print("Feasible:", result["feasible"])
    print("Violations:", result["violations"])

    assert result["feasible"] is False

    # Test 2: Invalid truck route

    test_solution = deepcopy(solution)

    test_solution.vehicle_pairs[0].truck_route.pop()

    result = validator.validate_solution(
        test_solution,
        max_customers
    )

    print("\nInvalid Truck Route Test")
    print("Feasible:", result["feasible"])
    print("Violations:", result["violations"])

    assert result["feasible"] is False

    # Test 3: Overlapping sorties

    test_solution = deepcopy(solution)

    test_solution.vehicle_pairs[0].sorties[0].recovery_node = 8

    result = validator.validate_solution(
        test_solution,
        max_customers
    )

    print("\nOverlapping Sorties Test")
    print("Feasible:", result["feasible"])
    print("Violations:", result["violations"])

    assert result["feasible"] is False

    # Test 4: Unknown vehicle pair

    test_solution = deepcopy(solution)

    test_solution.vehicle_pairs[0].pair_id = 999

    result = validator.validate_solution(
        test_solution,
        max_customers
    )

    print("\nUnknown Vehicle Pair Test")
    print("Feasible:", result["feasible"])
    print("Violations:", result["violations"])

    assert result["feasible"] is False

    # Test 5: Partial solution

    test_solution = deepcopy(solution)

    test_solution.vehicle_pairs[0].truck_route.remove(7)

    test_solution.unserved_customers.append(7)

    result = validator.validate_solution(
        test_solution,
        max_customers,
        allow_unserved=True
    )

    print("\nPartial Solution Test")
    print("Feasible:", result["feasible"])
    print("Violations:", result["violations"])

    assert result["feasible"] is True

    # Test 6: Partial solution as final solution

    result = validator.validate_solution(
        test_solution,
        max_customers,
        allow_unserved=False
    )

    print("\nIncomplete Final Solution Test")
    print("Feasible:", result["feasible"])
    print("Violations:", result["violations"])

    assert result["feasible"] is False

    # Test 7: Original solution

    result = validator.validate_solution(
        solution,
        max_customers
    )

    assert result["feasible"] is True

    print("\nAll integrated structural tests passed!")